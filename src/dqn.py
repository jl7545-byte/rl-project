"""Continuous-feature Double DQN with feasible-action masking and reserve shaping."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean, stdev
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .controllers import Policy, TariffRule, perfect_foresight, rollout
from .deployment import (
    DEPLOYMENT_SPLIT,
    PRICE_EVENTS,
    STRESS_PRICE,
    deployment_days,
    deployment_manifest,
    training_price_bins,
)
from .env import Alert, BatteryConfig, BatteryEnv, Observation, feasible_actions
from .evaluate import SEEDS, SETTINGS, _write_json, paired_delta, quantile
from .sarsa import ReserveReward
from .scenarios import Event, Scenario, Variant, build_manifest, generate_split
from .train import RESERVE_CANDIDATES, _select_rules, validation_score


ACTIONS: tuple[float, ...] = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
ACTION_TO_IDX: dict[float, int] = {a: i for i, a in enumerate(ACTIONS)}
STATE_DIM = 24 + 4 + 3  # 24 hour one-hot + 4 continuous features + 3 alert one-hot
DEFAULT_EPOCHS = 20
MILESTONES = (1, 2, 4, 8, 12, 16, 20)


def encode_continuous(obs: Observation, capacity_kwh: float) -> list[float]:
    """Encode observation with continuous physical features (no price/load binning)."""
    vec = [0.0] * STATE_DIM
    vec[obs.hour] = 1.0
    vec[24] = obs.soc_kwh / max(capacity_kwh, 1e-6)
    vec[25] = obs.soc_kwh / 6.0
    vec[26] = obs.inputs.price_per_kwh / 0.30
    vec[27] = obs.inputs.load_kwh / 2.0
    alert_offset = {
        Alert.NOT_APPLICABLE: 28,
        Alert.NO_ALERT: 29,
        Alert.ALERT: 30,
    }[obs.inputs.alert]
    vec[alert_offset] = 1.0
    return vec


def _eps_greedy_entropy(n_actions: int, epsilon: float) -> float:
    """Shannon entropy (nats) of the epsilon-greedy behavior policy over n_actions feasible actions."""
    if n_actions <= 1:
        return 0.0
    p_other = epsilon / n_actions
    p_greedy = 1.0 - epsilon + p_other
    h = -p_greedy * math.log(p_greedy) if p_greedy > 0.0 else 0.0
    if p_other > 0.0:
        h -= (n_actions - 1) * p_other * math.log(p_other)
    return h


def action_mask(actions: tuple[float, ...]) -> list[bool]:
    allowed = set(actions)
    return [a in allowed for a in ACTIONS]


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, hidden_dim: int = 128, num_actions: int = len(ACTIONS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNPolicy:
    """Greedy callable wrapper around a trained QNetwork matching Policy interface."""

    def __init__(self, net: QNetwork, capacity_kwh: float) -> None:
        self.net = net
        self.capacity_kwh = capacity_kwh
        self.net.eval()

    def __call__(self, obs: Observation, actions: tuple[float, ...]) -> float:
        x = torch.tensor(encode_continuous(obs, self.capacity_kwh), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.net(x).squeeze(0)
        best_action = max(
            actions,
            key=lambda a: (float(q_vals[ACTION_TO_IDX[a]].item()), -abs(a), -a),
        )
        return best_action


def _eval_rows(days: Iterable[Scenario], policy: Policy, battery: BatteryConfig) -> list[dict]:
    if isinstance(policy, DQNPolicy):
        return _eval_dqn_fast(tuple(days), policy.net, battery)
    rows = []
    for day in days:
        summary, _ = rollout(day.hours, policy, battery)
        rows.append({
            "day_id": day.day_id,
            "base_day_id": day.base_day_id,
            "event": day.event.value,
            "variant": day.variant.value,
            "adjusted_bill": summary.adjusted_bill,
            "operating_cost": summary.operating_cost,
        })
    return rows


def _metrics(rows: list[dict]) -> dict:
    bills = [r["adjusted_bill"] for r in rows]
    return {
        "adjusted_bill_mean": mean(bills),
        "adjusted_bill_p90": quantile(bills, 0.9),
        "operating_cost_mean": mean(r["operating_cost"] for r in rows),
    }


class TensorReplayBuffer:
    """Preallocated tensor ring buffer to avoid per-batch Python-to-Tensor conversion overhead."""

    def __init__(self, capacity: int, state_dim: int, num_actions: int) -> None:
        self.capacity = capacity
        self.s = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.a = torch.zeros((capacity, 1), dtype=torch.int64)
        self.r = torch.zeros(capacity, dtype=torch.float32)
        self.ns = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.nm = torch.ones((capacity, num_actions), dtype=torch.bool)
        self.d = torch.zeros(capacity, dtype=torch.float32)
        self.pos = 0
        self.size = 0

    def push_batch(
        self,
        s: torch.Tensor,
        a_idx: torch.Tensor,
        r: torch.Tensor,
        ns: torch.Tensor,
        nm: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        n = s.shape[0]
        end = self.pos + n
        if end <= self.capacity:
            sl = slice(self.pos, end)
            self.s[sl] = s
            self.a[sl, 0] = a_idx
            self.r[sl] = r
            self.ns[sl] = ns
            self.nm[sl] = nm
            self.d[sl] = done
        else:
            first = self.capacity - self.pos
            second = n - first
            self.s[self.pos:] = s[:first]
            self.a[self.pos:, 0] = a_idx[:first]
            self.r[self.pos:] = r[:first]
            self.ns[self.pos:] = ns[:first]
            self.nm[self.pos:] = nm[:first]
            self.d[self.pos:] = done[:first]
            self.s[:second] = s[first:]
            self.a[:second, 0] = a_idx[first:]
            self.r[:second] = r[first:]
            self.ns[:second] = ns[first:]
            self.nm[:second] = nm[first:]
            self.d[:second] = done[first:]
        self.pos = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, gen: torch.Generator):
        idx = torch.randint(0, self.size, (batch_size,), generator=gen)
        return self.s[idx], self.a[idx], self.r[idx], self.ns[idx], self.nm[idx], self.d[idx]


def _eval_dqn_fast(days: tuple[Scenario, ...], net: QNetwork, battery: BatteryConfig) -> list[dict]:
    """Batched greedy evaluation of QNetwork across all days in lockstep over hours 0..23."""
    net.eval()
    n = len(days)
    envs = [BatteryEnv(battery) for _ in range(n)]
    obs_list = [env.reset(day.hours) for env, day in zip(envs, days, strict=True)]
    cap = battery.capacity_kwh

    for _hour in range(24):
        s_t = torch.tensor([encode_continuous(o, cap) for o in obs_list], dtype=torch.float32)
        masks = [action_mask(env.feasible_actions()) for env in envs]
        m_t = torch.tensor(masks, dtype=torch.bool)
        with torch.no_grad():
            q_vals = net(s_t).masked_fill(~m_t, -1e9)
            act_indices = q_vals.argmax(dim=1).tolist()
        next_obs = []
        for env, a_idx in zip(envs, act_indices, strict=True):
            step = env.step(ACTIONS[a_idx])
            next_obs.append(step.observation)
        obs_list = next_obs

    rows = []
    for day, env in zip(days, envs, strict=True):
        summary = env.summary()
        rows.append({
            "day_id": day.day_id,
            "base_day_id": day.base_day_id,
            "event": day.event.value,
            "variant": day.variant.value,
            "adjusted_bill": summary.adjusted_bill,
            "operating_cost": summary.operating_cost,
        })
    return rows


def train_dqn(
    train_days: tuple[Scenario, ...],
    val_days: tuple[Scenario, ...],
    *,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    reserve: ReserveReward = ReserveReward(),
    battery: BatteryConfig = BatteryConfig(),
    lr: float = 1e-3,
    batch_size: int = 256,
    buffer_capacity: int = 60_000,
    rollout_batch: int = 40,
    updates_per_rollout: int = 40,
    tau: float = 0.01,
    hidden_dim: int = 128,
    milestones: tuple[int, ...] = (),
    test_days: tuple[Scenario, ...] | None = None,
) -> tuple[DQNPolicy, list[dict], list[dict]]:
    """Train Double DQN on fixed 24-hour undiscounted episodes with feasible-action masking."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    order_rng = Random(seed)
    explore_rng = Random(seed ^ 0x44514E53)
    sample_gen = torch.Generator().manual_seed(seed ^ 0x5245504C)

    online = QNetwork(STATE_DIM, hidden_dim, len(ACTIONS))
    target = QNetwork(STATE_DIM, hidden_dim, len(ACTIONS))
    target.load_state_dict(online.state_dict())
    target.eval()

    n_chunks = (len(train_days) + rollout_batch - 1) // rollout_batch
    total_updates = epochs * n_chunks * updates_per_rollout
    optimizer = torch.optim.Adam(online.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_updates), eta_min=1e-4)

    buffer = TensorReplayBuffer(buffer_capacity, STATE_DIM, len(ACTIONS))
    zero_state = [0.0] * STATE_DIM
    all_true = [True] * len(ACTIONS)
    milestone_set = set(milestones)
    cap = battery.capacity_kwh

    curve: list[dict] = []
    snapshots: list[dict] = []
    best_val = float("inf")
    best_state = {k: v.clone() for k, v in online.state_dict().items()}
    best_epoch = 0

    for epoch in range(epochs):
        epsilon = 0.25 + (0.02 - 0.25) * epoch / max(1, epochs - 1)
        indices = list(range(len(train_days)))
        order_rng.shuffle(indices)
        total_cost = 0.0
        total_return = 0.0
        total_loss = 0.0
        loss_updates = 0
        total_entropy = 0.0
        total_env_steps = 0
        online.eval()

        for start in range(0, len(indices), rollout_batch):
            chunk_idx = indices[start:start + rollout_batch]
            b = len(chunk_idx)
            envs = [BatteryEnv(battery) for _ in range(b)]
            obs_list = [env.reset(train_days[i].hours) for env, i in zip(envs, chunk_idx, strict=True)]

            s_buf, a_buf, r_buf, ns_buf, nm_buf, d_buf = [], [], [], [], [], []
            for _hour in range(24):
                s_vecs = [encode_continuous(o, cap) for o in obs_list]
                feas_list = [env.feasible_actions() for env in envs]
                masks = [action_mask(fa) for fa in feas_list]
                s_t = torch.tensor(s_vecs, dtype=torch.float32)
                m_t = torch.tensor(masks, dtype=torch.bool)
                with torch.no_grad():
                    q_vals = online(s_t).masked_fill(~m_t, -1e9)
                    greedy_idx = q_vals.argmax(dim=1).tolist()

                chosen_idx = []
                for g_idx, fa in zip(greedy_idx, feas_list, strict=True):
                    total_entropy += _eps_greedy_entropy(len(fa), epsilon)
                    total_env_steps += 1
                    if explore_rng.random() < epsilon:
                        act = fa[int(explore_rng.random() * len(fa))]
                        chosen_idx.append(ACTION_TO_IDX[act])
                    else:
                        chosen_idx.append(g_idx)

                next_obs = []
                ns_vecs = []
                nm_vecs = []
                rewards = []
                dones = []
                for env, a_idx in zip(envs, chosen_idx, strict=True):
                    step = env.step(ACTIONS[a_idx])
                    rec_obs = step.record.observation
                    rew = step.reward + rec_obs.inputs.load_kwh * rec_obs.inputs.price_per_kwh - reserve.penalty(step)
                    total_return += rew
                    rewards.append(rew)
                    done = step.observation is None
                    dones.append(1.0 if done else 0.0)
                    if done:
                        ns_vecs.append(zero_state)
                        nm_vecs.append(all_true)
                    else:
                        ns_vecs.append(encode_continuous(step.observation, cap))
                        nm_vecs.append(action_mask(env.feasible_actions()))
                    next_obs.append(step.observation)

                s_buf.extend(s_vecs)
                a_buf.extend(chosen_idx)
                r_buf.extend(rewards)
                ns_buf.extend(ns_vecs)
                nm_buf.extend(nm_vecs)
                d_buf.extend(dones)
                obs_list = next_obs

            for env in envs:
                total_cost += env.summary().operating_cost

            buffer.push_batch(
                torch.tensor(s_buf, dtype=torch.float32),
                torch.tensor(a_buf, dtype=torch.int64),
                torch.tensor(r_buf, dtype=torch.float32),
                torch.tensor(ns_buf, dtype=torch.float32),
                torch.tensor(nm_buf, dtype=torch.bool),
                torch.tensor(d_buf, dtype=torch.float32),
            )

            if buffer.size >= batch_size * 4:
                online.train()
                for _ in range(updates_per_rollout):
                    s_t, a_t, r_t, ns_t, nm_t, d_t = buffer.sample(batch_size, sample_gen)

                    q_sa = online(s_t).gather(1, a_t).squeeze(1)
                    with torch.no_grad():
                        next_online_q = online(ns_t).masked_fill(~nm_t, -1e9)
                        next_best_a = next_online_q.argmax(dim=1, keepdim=True)
                        next_target_q = target(ns_t).gather(1, next_best_a).squeeze(1)
                        td_target = r_t + (1.0 - d_t) * next_target_q

                    loss = F.smooth_l1_loss(q_sa, td_target)
                    total_loss += float(loss.item())
                    loss_updates += 1
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                    optimizer.step()
                    scheduler.step()

                    with torch.no_grad():
                        for tp, op in zip(target.parameters(), online.parameters()):
                            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)
                online.eval()

        ep_num = epoch + 1
        val_rows = _eval_dqn_fast(val_days, online, battery)
        val_score = validation_score(val_days, [r["operating_cost"] for r in val_rows])
        if val_score < best_val:
            best_val = val_score
            best_epoch = ep_num
            best_state = {k: v.clone() for k, v in online.state_dict().items()}

        curve.append({
            "epoch": ep_num,
            "epsilon": epsilon,
            "mean_operating_cost": total_cost / len(train_days),
            "mean_learning_return": total_return / len(train_days),
            "validation_score": val_score,
            "mean_huber_loss": total_loss / max(1, loss_updates),
            "mean_policy_entropy": total_entropy / max(1, total_env_steps),
        })

        if ep_num in milestone_set:
            snap = {"epoch": ep_num, "validation_score": val_score}
            if test_days is not None:
                test_rows = _eval_dqn_fast(test_days, online, battery)
                snap["test_all"] = _metrics(test_rows)
                snap["test_normal"] = _metrics([r for r in test_rows if r["event"] == Event.NORMAL.value])
                snap["test_spike"] = _metrics([r for r in test_rows if r["event"] != Event.NORMAL.value])
            snapshots.append(snap)

    # Restore the best validation checkpoint (strictly validation-selected, zero test leakage).
    online.load_state_dict(best_state)
    best_policy = DQNPolicy(online, battery.capacity_kwh)
    curve[-1]["best_val_epoch"] = best_epoch
    curve[-1]["best_val_score"] = best_val
    return best_policy, curve, snapshots


def _eval_deployment_pool(
    days: tuple[Scenario, ...],
    policy: Policy,
    tariff: Policy,
    battery: BatteryConfig,
    support_bins: frozenset[int],
) -> dict:
    """Evaluate raw continuous-feature DQN on the frozen 500-day price-shock pool WITHOUT fallback."""
    from .deployment import price_bin

    strong_rows = []
    tariff_rows = []
    triggered_total = 0
    idle_at_trigger = 0
    infeasible_discharge_at_trigger = 0
    for day in days:
        if day.variant is not Variant.STRONG_SPIKE or day.event not in PRICE_EVENTS:
            continue
        dqn_sum, dqn_hist = rollout(day.hours, policy, battery)
        tar_sum, _ = rollout(day.hours, tariff, battery)
        strong_rows.append({
            "day_id": day.day_id,
            "adjusted_bill": dqn_sum.adjusted_bill,
            "operating_cost": dqn_sum.operating_cost,
        })
        tariff_rows.append({
            "day_id": day.day_id,
            "adjusted_bill": tar_sum.adjusted_bill,
            "operating_cost": tar_sum.operating_cost,
        })
        for rec in dqn_hist:
            if price_bin(rec.observation.inputs.price_per_kwh) not in support_bins:
                triggered_total += 1
                if rec.action_kwh == 0.0:
                    idle_at_trigger += 1
                if not any(a < 0 for a in feasible_actions(rec.observation, battery)):
                    infeasible_discharge_at_trigger += 1

    discharged = triggered_total - idle_at_trigger
    return {
        "n_days": len(strong_rows),
        "metrics": _metrics(strong_rows),
        "tariff_metrics": _metrics(tariff_rows),
        "vs_tariff": paired_delta(strong_rows, tariff_rows),
        "triggered_hours": triggered_total,
        "discharged_at_trigger": discharged,
        "idle_at_trigger": idle_at_trigger,
        "no_feasible_discharge_at_trigger": infeasible_discharge_at_trigger,
        "discharge_rate": discharged / triggered_total if triggered_total else 0.0,
    }


def _run_seed_job(setting: str, seed: int, epochs: int, checkpoint_dir: Path | None) -> dict:
    battery = SETTINGS[setting]
    train_days = generate_split("train")
    val_days = generate_split("validation")
    test_days = generate_split("test")
    stress_days = generate_split("stress")
    dep_days = deployment_days()
    support_bins = training_price_bins()
    tariff, reserve_rule, baseline_val = _select_rules(val_days, battery)

    # 1) Unshaped continuous Double DQN
    pol_off, curve_off, snaps_off = train_dqn(
        train_days, val_days,
        seed=seed, epochs=epochs, reserve=ReserveReward(), battery=battery,
        milestones=MILESTONES, test_days=test_days,
    )

    # 2) Reserve-shaped continuous Double DQN (select shaping setting strictly on validation)
    shaped_candidates = []
    for reward in RESERVE_CANDIDATES:
        pol_cand, curve_cand, snaps_cand = train_dqn(
            train_days, val_days,
            seed=seed, epochs=epochs, reserve=reward, battery=battery,
            milestones=MILESTONES, test_days=test_days,
        )
        val_score = curve_cand[-1]["best_val_score"]
        shaped_candidates.append((val_score, reward, pol_cand, curve_cand, snaps_cand))
    best_val_on, best_reward, pol_on, curve_on, snaps_on = min(shaped_candidates, key=lambda x: x[0])

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "setting": setting,
                "seed": seed,
                "epochs": epochs,
                "battery": asdict(battery),
                "reserve_on": asdict(best_reward),
                "dqn_reserve_off": pol_off.net.state_dict(),
                "dqn_reserve_on": pol_on.net.state_dict(),
            },
            checkpoint_dir / f"dqn-{setting}-seed{seed}.pt",
        )

    policies: dict[str, Policy] = {
        "tariff": tariff,
        "reserve_rule": reserve_rule,
        "dqn_reserve_off": pol_off,
        "dqn_reserve_on": pol_on,
    }

    cohorts = {
        "test/all": test_days,
        "test/normal": tuple(d for d in test_days if d.event is Event.NORMAL),
        "test/spike": tuple(d for d in test_days if d.event is not Event.NORMAL),
        "test/price_spike": tuple(d for d in test_days if d.event is Event.PRICE),
        "test/load_spike": tuple(d for d in test_days if d.event is Event.LOAD),
        "test/joint_spike": tuple(d for d in test_days if d.event is Event.JOINT),
        "test/true_alert": tuple(
            d for d in test_days if d.event is not Event.NORMAL and d.hours[16].alert is Alert.ALERT
        ),
        "test/missed_alert": tuple(
            d for d in test_days if d.event is not Event.NORMAL and d.hours[16].alert is Alert.NO_ALERT
        ),
        "test/false_alarm": tuple(
            d for d in test_days if d.event is Event.NORMAL and d.hours[16].alert is Alert.ALERT
        ),
        "stress/standard/spike": tuple(
            d for d in stress_days if d.variant is Variant.STANDARD and d.event is not Event.NORMAL
        ),
        "stress/strong_spike/spike": tuple(
            d for d in stress_days if d.variant is Variant.STRONG_SPIKE and d.event is not Event.NORMAL
        ),
        "stress/noisy_alert/spike": tuple(
            d for d in stress_days if d.variant is Variant.NOISY_ALERT and d.event is not Event.NORMAL
        ),
    }

    eval_out = {}
    for cname, cdays in cohorts.items():
        by_pol = {pname: _eval_rows(cdays, pol, battery) for pname, pol in policies.items()}
        metrics = {pname: _metrics(rows) for pname, rows in by_pol.items()}
        contrasts = {
            f"{pname}_vs_tariff": paired_delta(by_pol[pname], by_pol["tariff"])
            for pname in policies if pname != "tariff"
        }
        contrasts["dqn_on_vs_off"] = paired_delta(by_pol["dqn_reserve_on"], by_pol["dqn_reserve_off"])
        contrasts["dqn_off_vs_reserve_rule"] = paired_delta(by_pol["dqn_reserve_off"], by_pol["reserve_rule"])
        contrasts["dqn_on_vs_reserve_rule"] = paired_delta(by_pol["dqn_reserve_on"], by_pol["reserve_rule"])
        eval_out[cname] = {"n_days": len(cdays), "metrics": metrics, "contrasts": contrasts}

    dep_eval = {
        arm: _eval_deployment_pool(dep_days, policies[arm], tariff, battery, support_bins)
        for arm in ("dqn_reserve_off", "dqn_reserve_on")
    }

    return {
        "setting": setting,
        "seed": seed,
        "epochs": epochs,
        "selected_reserve": asdict(best_reward),
        "best_val_epochs": {
            "dqn_reserve_off": curve_off[-1]["best_val_epoch"],
            "dqn_reserve_on": curve_on[-1]["best_val_epoch"],
        },
        "baseline_validation_scores": baseline_val,
        "curves": {"dqn_reserve_off": curve_off, "dqn_reserve_on": curve_on},
        "snapshots": {"dqn_reserve_off": snaps_off, "dqn_reserve_on": snaps_on},
        "cohorts": eval_out,
        "deployment_price_shock": dep_eval,
    }


def _stat(values: list[float]) -> dict:
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0, "by_seed": values}


def _aggregate_setting(seed_jobs: list[dict], battery: BatteryConfig) -> dict:
    cohort_names = list(seed_jobs[0]["cohorts"].keys())
    cohorts_agg = {}
    for cname in cohort_names:
        pol_names = list(seed_jobs[0]["cohorts"][cname]["metrics"].keys())
        contrast_names = list(seed_jobs[0]["cohorts"][cname]["contrasts"].keys())
        cohorts_agg[cname] = {
            "n_days": seed_jobs[0]["cohorts"][cname]["n_days"],
            "metrics": {
                pname: {
                    mk: _stat([job["cohorts"][cname]["metrics"][pname][mk] for job in seed_jobs])
                    for mk in seed_jobs[0]["cohorts"][cname]["metrics"][pname]
                }
                for pname in pol_names
            },
            "contrasts": {
                kname: {
                    ck: _stat([job["cohorts"][cname]["contrasts"][kname][ck] for job in seed_jobs])
                    for ck in seed_jobs[0]["cohorts"][cname]["contrasts"][kname]
                }
                for kname in contrast_names
            },
        }

    dep_agg = {}
    for arm in ("dqn_reserve_off", "dqn_reserve_on"):
        dep_items = [job["deployment_price_shock"][arm] for job in seed_jobs]
        trig = sum(x["triggered_hours"] for x in dep_items)
        disch = sum(x["discharged_at_trigger"] for x in dep_items)
        idle = sum(x["idle_at_trigger"] for x in dep_items)
        infeas = sum(x["no_feasible_discharge_at_trigger"] for x in dep_items)
        dep_agg[arm] = {
            "n_days_per_seed": dep_items[0]["n_days"],
            "triggered_hours_total": trig,
            "discharged_at_trigger_total": disch,
            "idle_at_trigger_total": idle,
            "no_feasible_discharge_at_trigger_total": infeas,
            "discharge_rate": disch / trig if trig else 0.0,
            "metrics": {
                mk: _stat([x["metrics"][mk] for x in dep_items])
                for mk in dep_items[0]["metrics"]
            },
            "vs_tariff": {
                ck: _stat([x["vs_tariff"][ck] for x in dep_items])
                for ck in dep_items[0]["vs_tariff"]
            },
        }

    curves_agg = {}
    for arm in ("dqn_reserve_off", "dqn_reserve_on"):
        n_ep = len(seed_jobs[0]["curves"][arm])
        curves_agg[arm] = [
            {
                "epoch": ep + 1,
                "epsilon": seed_jobs[0]["curves"][arm][ep]["epsilon"],
                "mean_operating_cost": _stat([job["curves"][arm][ep]["mean_operating_cost"] for job in seed_jobs]),
                "mean_learning_return": _stat([job["curves"][arm][ep]["mean_learning_return"] for job in seed_jobs]),
                "validation_score": _stat([job["curves"][arm][ep]["validation_score"] for job in seed_jobs]),
                "mean_huber_loss": _stat([job["curves"][arm][ep]["mean_huber_loss"] for job in seed_jobs]),
                "mean_policy_entropy": _stat([job["curves"][arm][ep]["mean_policy_entropy"] for job in seed_jobs]),
            }
            for ep in range(n_ep)
        ]

    return {
        "battery": asdict(battery),
        "selected_hyperparams": [
            {
                "seed": job["seed"],
                "selected_reserve": job["selected_reserve"],
                "best_val_epochs": job["best_val_epochs"],
            }
            for job in seed_jobs
        ],
        "cohorts": cohorts_agg,
        "curves": curves_agg,
        "deployment_price_shock": dep_agg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--manifest", type=Path, default=Path("scenario_manifest.json"))
    parser.add_argument("--deployment-manifest", type=Path, default=Path("deployment_manifest.json"))
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()

    manifest = build_manifest()
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Scenario data does not match the frozen manifest.")
    dep_manifest = deployment_manifest(deployment_days(), training_price_bins())
    if dep_manifest != json.loads(args.deployment_manifest.read_text(encoding="utf-8")):
        parser.error("Deployment pool does not match the frozen deployment manifest.")

    ckpt_dir = (args.out / "dqn_checkpoints") if args.save_checkpoints else None
    results_by_key = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_seed_job, setting, seed, args.epochs, ckpt_dir): (setting, seed)
            for setting in SETTINGS for seed in args.seeds
        }
        for fut in as_completed(futures):
            setting, seed = futures[fut]
            results_by_key[setting, seed] = fut.result()
            print(f"Finished DQN {setting}, seed {seed} ({args.epochs} epochs)", flush=True)

    output = {
        "protocol": "continuous-double-dqn-v1",
        "epochs": args.epochs,
        "seeds": args.seeds,
        "architecture": {"state_dim": STATE_DIM, "hidden_dim": 128, "num_actions": len(ACTIONS)},
        "settings": {
            setting: _aggregate_setting([results_by_key[setting, s] for s in args.seeds], battery)
            for setting, battery in SETTINGS.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_name = "dqn_results.json" if tuple(args.seeds) == SEEDS else "dqn_pilot.json"
    _write_json(args.out / out_name, output)

    for setting in SETTINGS:
        st = output["settings"][setting]
        print(f"\n=== DQN {setting} ({len(args.seeds)} seeds, {args.epochs} epochs) ===")
        for cname in ("test/all", "test/normal", "test/spike", "test/missed_alert", "stress/strong_spike/spike"):
            m = st["cohorts"][cname]["metrics"]
            c = st["cohorts"][cname]["contrasts"]
            print(f"  [{cname}]")
            print(f"    tariff         : adj={m['tariff']['adjusted_bill_mean']['mean']:.4f}, op={m['tariff']['operating_cost_mean']['mean']:.4f}")
            print(f"    reserve_rule   : adj={m['reserve_rule']['adjusted_bill_mean']['mean']:.4f} (vs T: {c['reserve_rule_vs_tariff']['adjusted_bill_mean_delta']['mean']:+.4f}), op={m['reserve_rule']['operating_cost_mean']['mean']:.4f}")
            for arm in ("dqn_reserve_off", "dqn_reserve_on"):
                d_adj = c[f"{arm}_vs_tariff"]["adjusted_bill_mean_delta"]
                d_p90 = c[f"{arm}_vs_tariff"]["adjusted_bill_p90_delta"]
                op_m = m[arm]["operating_cost_mean"]
                print(
                    f"    {arm:15s}: adj={m[arm]['adjusted_bill_mean']['mean']:.4f} "
                    f"(vs T: {d_adj['mean']:+.4f}±{d_adj['sd']:.4f}, p90: {d_p90['mean']:+.4f}±{d_p90['sd']:.4f}), "
                    f"op={op_m['mean']:.4f}"
                )
        print("  [Deployment 500-day OOD $0.75/kWh pool — NO fallback]")
        for arm in ("dqn_reserve_off", "dqn_reserve_on"):
            dp = st["deployment_price_shock"][arm]
            vt = dp["vs_tariff"]["adjusted_bill_mean_delta"]
            print(
                f"    {arm:15s}: discharge={dp['discharged_at_trigger_total']}/{dp['triggered_hours_total']} "
                f"({dp['discharge_rate']*100:.1f}%, infeas={dp['no_feasible_discharge_at_trigger_total']}), "
                f"vs tariff={vt['mean']:+.4f}±{vt['sd']:.4f}"
            )


if __name__ == "__main__":
    main()
