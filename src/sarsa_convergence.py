"""Diagnostic 50-epoch SARSA convergence study across all five seeds and both batteries."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean, stdev

from .controllers import Policy, TariffRule, perfect_foresight, rollout
from .env import Alert, BatteryConfig, BatteryEnv, Observation
from .evaluate import SETTINGS, SEEDS, _write_json, paired_delta, quantile
from .sarsa import ReserveReward, Sarsa, encode
from .scenarios import Event, Scenario, Variant, build_manifest, generate_split
from .train import ALPHAS, RESERVE_CANDIDATES, TRACE_LAMBDA, _select_rules, validation_score


EPOCHS = 50
MILESTONES = (1, 2, 4, 8, 12, 16, 20, 30, 40, 50)
ARM_SPECS = (
    ("lambda_zero_reserve_off", 0.0, False),
    ("lambda_positive_reserve_off", TRACE_LAMBDA, False),
    ("lambda_zero_reserve_on", 0.0, True),
    ("lambda_positive_reserve_on", TRACE_LAMBDA, True),
)


def _eval_cohort(days: tuple[Scenario, ...], policy: Policy, battery: BatteryConfig) -> list[dict]:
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


def _train_with_snapshots(
    train_days: tuple[Scenario, ...],
    val_days: tuple[Scenario, ...],
    test_days: tuple[Scenario, ...] | None,
    *,
    seed: int,
    epochs: int,
    alpha: float,
    trace_lambda: float,
    reserve: ReserveReward,
    battery: BatteryConfig,
    milestones: tuple[int, ...] = (),
) -> tuple[Sarsa, list[dict], list[dict]]:
    """Train tabular SARSA identically to sarsa.train while logging milestone greedy snapshots."""
    env = BatteryEnv(battery)
    agent = Sarsa(alpha, trace_lambda)
    order_rng = Random(seed)
    explore_rng = Random(seed ^ 0x5341525341)
    milestone_set = set(milestones)

    curve = []
    snapshots = []
    for epoch in range(epochs):
        epsilon = 0.25 + (0.05 - 0.25) * epoch / max(1, epochs - 1)
        indices = list(range(len(train_days)))
        order_rng.shuffle(indices)
        total_cost = 0.0
        total_return = 0.0
        total_sq_td_error = 0.0
        total_entropy = 0.0
        total_steps = 0

        def choose(obs: Observation):
            nonlocal total_entropy
            state = encode(obs)
            actions = env.feasible_actions()
            total_entropy += _eps_greedy_entropy(len(actions), epsilon)
            explore, index = explore_rng.random(), explore_rng.random()
            action = actions[int(index * len(actions))] if explore < epsilon else agent.greedy_action(state, actions)
            return state, action

        for idx in indices:
            agent.start_episode()
            current = choose(env.reset(train_days[idx].hours))
            while True:
                step = env.step(current[1])
                obs = step.record.observation
                reward = step.reward + obs.inputs.load_kwh * obs.inputs.price_per_kwh - reserve.penalty(step)
                total_return += reward
                following = choose(step.observation) if step.observation is not None else None
                td_error = reward + (agent.q.get(following, 0.0) if following is not None else 0.0) - agent.q.get(current, 0.0)
                total_sq_td_error += td_error * td_error
                total_steps += 1
                agent.update(current, reward, following)
                if following is None:
                    break
                current = following
            total_cost += env.summary().operating_cost

        ep_num = epoch + 1
        curve.append({
            "epoch": ep_num,
            "epsilon": epsilon,
            "mean_operating_cost": total_cost / len(train_days),
            "mean_learning_return": total_return / len(train_days),
            "mean_squared_td_error": total_sq_td_error / max(1, total_steps),
            "mean_policy_entropy": total_entropy / max(1, total_steps),
        })

        if ep_num in milestone_set:
            val_rows = _eval_cohort(val_days, agent, battery)
            val_score = validation_score(val_days, [r["operating_cost"] for r in val_rows])
            snap = {"epoch": ep_num, "validation_score": val_score, "q_entries": len(agent.q)}
            if test_days is not None:
                test_rows = _eval_cohort(test_days, agent, battery)
                norm_rows = [r for r in test_rows if r["event"] == Event.NORMAL.value]
                spike_rows = [r for r in test_rows if r["event"] != Event.NORMAL.value]
                snap["test_all"] = _metrics(test_rows)
                snap["test_normal"] = _metrics(norm_rows)
                snap["test_spike"] = _metrics(spike_rows)
            snapshots.append(snap)

    return agent, curve, snapshots


def _run_seed_job(setting: str, seed: int, epochs: int) -> dict:
    battery = SETTINGS[setting]
    train_days = generate_split("train")
    val_days = generate_split("validation")
    test_days = generate_split("test")
    stress_days = generate_split("stress")
    tariff, reserve_rule, baseline_val = _select_rules(val_days, battery)

    # Same validation selection protocol as src/train.py (test days are never used for selection).
    lambdas = (0.0, TRACE_LAMBDA)
    off_candidates = {}
    for alpha in ALPHAS:
        off_candidates[alpha] = []
        for lam in lambdas:
            agent, curve, _ = _train_with_snapshots(
                train_days, val_days, None,
                seed=seed, epochs=epochs, alpha=alpha, trace_lambda=lam,
                reserve=ReserveReward(), battery=battery, milestones=(epochs,),
            )
            val_rows = _eval_cohort(val_days, agent, battery)
            score = validation_score(val_days, [r["operating_cost"] for r in val_rows])
            off_candidates[alpha].append((score, agent, curve))
    best_alpha = min(ALPHAS, key=lambda a: mean(item[0] for item in off_candidates[a]))

    on_candidates = {}
    for reward in RESERVE_CANDIDATES:
        on_candidates[reward] = []
        for lam in lambdas:
            agent, curve, _ = _train_with_snapshots(
                train_days, val_days, None,
                seed=seed, epochs=epochs, alpha=best_alpha, trace_lambda=lam,
                reserve=reward, battery=battery, milestones=(epochs,),
            )
            val_rows = _eval_cohort(val_days, agent, battery)
            score = validation_score(val_days, [r["operating_cost"] for r in val_rows])
            on_candidates[reward].append((score, agent, curve))
    best_reward = min(RESERVE_CANDIDATES, key=lambda r: mean(item[0] for item in on_candidates[r]))

    # Re-run only the 4 selected arms with milestone snapshots (exact same seed -> identical final agent).
    selected_agents = {}
    arm_logs = {}
    for name, lam, shaped in ARM_SPECS:
        rew = best_reward if shaped else ReserveReward()
        agent, curve, snapshots = _train_with_snapshots(
            train_days, val_days, test_days,
            seed=seed, epochs=epochs, alpha=best_alpha, trace_lambda=lam,
            reserve=rew, battery=battery, milestones=MILESTONES,
        )
        selected_agents[name] = agent
        arm_logs[name] = {
            "trace_lambda": lam,
            "reserve": asdict(rew),
            "q_entries": len(agent.q),
            "curve": curve,
            "snapshots": snapshots,
        }

    # Evaluate final epoch policies on test + stress splits alongside deterministic baselines.
    policies: dict[str, Policy] = {
        "tariff": tariff,
        "reserve_rule": reserve_rule,
        **selected_agents,
    }
    cohorts = {
        "test/all": test_days,
        "test/normal": tuple(d for d in test_days if d.event is Event.NORMAL),
        "test/spike": tuple(d for d in test_days if d.event is not Event.NORMAL),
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
    for cohort_name, cohort_days in cohorts.items():
        by_pol = {pol_name: _eval_cohort(cohort_days, pol, battery) for pol_name, pol in policies.items()}
        metrics = {pol_name: _metrics(rows) for pol_name, rows in by_pol.items()}
        contrasts = {
            f"{pol_name}_vs_tariff": paired_delta(by_pol[pol_name], by_pol["tariff"])
            for pol_name in policies if pol_name != "tariff"
        }
        contrasts["reserve_at_lambda_positive"] = paired_delta(
            by_pol["lambda_positive_reserve_on"], by_pol["lambda_positive_reserve_off"]
        )
        contrasts["trace_with_reserve_on"] = paired_delta(
            by_pol["lambda_positive_reserve_on"], by_pol["lambda_zero_reserve_on"]
        )
        eval_out[cohort_name] = {"n_days": len(cohort_days), "metrics": metrics, "contrasts": contrasts}

    # Audit unsupported-price idle rate on strong_spike price-bearing days at epoch 50.
    strong_price_days = tuple(
        d for d in stress_days
        if d.variant is Variant.STRONG_SPIKE and d.event in (Event.PRICE, Event.JOINT)
    )
    ood_audit = {}
    for name, agent in selected_agents.items():
        total_spike_decisions = 0
        idle_decisions = 0
        for day in strong_price_days:
            _, hist = rollout(day.hours, agent, battery)
            for rec in hist:
                if rec.observation.inputs.price_per_kwh > 0.65:
                    total_spike_decisions += 1
                    if rec.action_kwh == 0.0:
                        idle_decisions += 1
        ood_audit[name] = {"total": total_spike_decisions, "idle": idle_decisions}

    return {
        "setting": setting,
        "seed": seed,
        "epochs": epochs,
        "alpha": best_alpha,
        "reserve": asdict(best_reward),
        "baseline_validation_scores": baseline_val,
        "arms": arm_logs,
        "cohorts": eval_out,
        "ood_audit": ood_audit,
    }


def _stat(values: list[float]) -> dict:
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0, "by_seed": values}


def _aggregate_setting(seed_jobs: list[dict], battery: BatteryConfig) -> dict:
    # Add oracle metrics on test/normal, test/spike, test/all for reference.
    test_days = generate_split("test")
    oracle_rows = []
    for day in test_days:
        plan = perfect_foresight(day.hours, battery)
        res, _ = rollout(day.hours, lambda obs, _: plan.actions[obs.hour], battery)
        oracle_rows.append({
            "day_id": day.day_id, "event": day.event.value,
            "adjusted_bill": res.adjusted_bill, "operating_cost": res.operating_cost,
        })
    oracle_metrics = {
        "test/all": _metrics(oracle_rows),
        "test/normal": _metrics([r for r in oracle_rows if r["event"] == Event.NORMAL.value]),
        "test/spike": _metrics([r for r in oracle_rows if r["event"] != Event.NORMAL.value]),
    }

    cohort_names = list(seed_jobs[0]["cohorts"].keys())
    cohorts_agg = {}
    for cname in cohort_names:
        pol_names = list(seed_jobs[0]["cohorts"][cname]["metrics"].keys())
        contrast_names = list(seed_jobs[0]["cohorts"][cname]["contrasts"].keys())
        metrics_agg = {}
        for pname in pol_names:
            metric_keys = list(seed_jobs[0]["cohorts"][cname]["metrics"][pname].keys())
            metrics_agg[pname] = {
                mk: _stat([job["cohorts"][cname]["metrics"][pname][mk] for job in seed_jobs])
                for mk in metric_keys
            }
        contrasts_agg = {}
        for kname in contrast_names:
            ckeys = list(seed_jobs[0]["cohorts"][cname]["contrasts"][kname].keys())
            contrasts_agg[kname] = {
                ck: _stat([job["cohorts"][cname]["contrasts"][kname][ck] for job in seed_jobs])
                for ck in ckeys
            }
        cohorts_agg[cname] = {
            "n_days": seed_jobs[0]["cohorts"][cname]["n_days"],
            "metrics": metrics_agg,
            "contrasts": contrasts_agg,
        }

    # Aggregate learning curves and milestone snapshots across seeds.
    milestones_agg = {}
    curves_agg = {}
    for name, _, _ in ARM_SPECS:
        n_eps = len(seed_jobs[0]["arms"][name]["curve"])
        curves_agg[name] = [
            {
                "epoch": ep + 1,
                "epsilon": seed_jobs[0]["arms"][name]["curve"][ep]["epsilon"],
                "mean_operating_cost": _stat(
                    [job["arms"][name]["curve"][ep]["mean_operating_cost"] for job in seed_jobs]
                ),
                "mean_learning_return": _stat(
                    [job["arms"][name]["curve"][ep]["mean_learning_return"] for job in seed_jobs]
                ),
                "mean_squared_td_error": _stat(
                    [job["arms"][name]["curve"][ep]["mean_squared_td_error"] for job in seed_jobs]
                ),
                "mean_policy_entropy": _stat(
                    [job["arms"][name]["curve"][ep]["mean_policy_entropy"] for job in seed_jobs]
                ),
            }
            for ep in range(n_eps)
        ]
        n_snaps = len(seed_jobs[0]["arms"][name]["snapshots"])
        milestones_agg[name] = [
            {
                "epoch": seed_jobs[0]["arms"][name]["snapshots"][i]["epoch"],
                "validation_score": _stat(
                    [job["arms"][name]["snapshots"][i]["validation_score"] for job in seed_jobs]
                ),
                "q_entries": _stat(
                    [job["arms"][name]["snapshots"][i]["q_entries"] for job in seed_jobs]
                ),
                "test_normal_adj_mean": _stat(
                    [job["arms"][name]["snapshots"][i]["test_normal"]["adjusted_bill_mean"] for job in seed_jobs]
                ),
                "test_spike_adj_mean": _stat(
                    [job["arms"][name]["snapshots"][i]["test_spike"]["adjusted_bill_mean"] for job in seed_jobs]
                ),
                "test_spike_adj_p90": _stat(
                    [job["arms"][name]["snapshots"][i]["test_spike"]["adjusted_bill_p90"] for job in seed_jobs]
                ),
                "test_all_op_mean": _stat(
                    [job["arms"][name]["snapshots"][i]["test_all"]["operating_cost_mean"] for job in seed_jobs]
                ),
            }
            for i in range(n_snaps)
        ]

    ood_total = {
        name: {
            "total": sum(job["ood_audit"][name]["total"] for job in seed_jobs),
            "idle": sum(job["ood_audit"][name]["idle"] for job in seed_jobs),
        }
        for name, _, _ in ARM_SPECS
    }

    return {
        "battery": asdict(battery),
        "oracle_test_metrics": oracle_metrics,
        "selected_hyperparams": [
            {"seed": job["seed"], "alpha": job["alpha"], "reserve": job["reserve"]}
            for job in seed_jobs
        ],
        "cohorts": cohorts_agg,
        "curves": curves_agg,
        "milestones": milestones_agg,
        "ood_audit": ood_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--manifest", type=Path, default=Path("scenario_manifest.json"))
    args = parser.parse_args()

    manifest = build_manifest()
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Scenario data does not match the frozen manifest.")

    results_by_key = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_seed_job, setting, seed, args.epochs): (setting, seed)
            for setting in SETTINGS for seed in SEEDS
        }
        for fut in as_completed(futures):
            setting, seed = futures[fut]
            results_by_key[setting, seed] = fut.result()
            print(f"Finished {setting}, seed {seed} ({args.epochs} epochs)", flush=True)

    output = {
        "protocol": "sarsa-convergence-v1",
        "epochs": args.epochs,
        "milestones": list(MILESTONES),
        "seeds": list(SEEDS),
        "settings": {
            setting: _aggregate_setting([results_by_key[setting, seed] for seed in SEEDS], battery)
            for setting, battery in SETTINGS.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    _write_json(args.out / "sarsa_convergence.json", output)

    # Print concise comparison against original 8-epoch summary if available.
    orig_path = args.out / "summary.json"
    orig = json.loads(orig_path.read_text(encoding="utf-8")) if orig_path.exists() else None
    for setting in SETTINGS:
        print(f"\n=== {setting} ({args.epochs} epochs vs 8 epochs) ===")
        st = output["settings"][setting]
        t_norm = st["cohorts"]["test/normal"]["metrics"]["tariff"]["adjusted_bill_mean"]["mean"]
        t_spk = st["cohorts"]["test/spike"]["metrics"]["tariff"]["adjusted_bill_mean"]["mean"]
        r_spk = st["cohorts"]["test/spike"]["metrics"]["reserve_rule"]["adjusted_bill_mean"]["mean"]
        print(f"  Tariff: normal=${t_norm:.4f}, spike=${t_spk:.4f} | Reserve rule: spike=${r_spk:.4f} (diff vs tariff=${r_spk - t_spk:+.4f})")
        for name, _, _ in ARM_SPECS:
            c_norm = st["cohorts"]["test/normal"]["contrasts"][f"{name}_vs_tariff"]["adjusted_bill_mean_delta"]
            c_spk = st["cohorts"]["test/spike"]["contrasts"][f"{name}_vs_tariff"]["adjusted_bill_mean_delta"]
            c_p90 = st["cohorts"]["test/spike"]["contrasts"][f"{name}_vs_tariff"]["adjusted_bill_p90_delta"]
            orig_str = ""
            if orig is not None:
                o_spk = orig["settings"][setting]["cohorts"]["test/spike"]["contrasts"][f"{name}_vs_tariff"]["adjusted_bill_mean_delta"]
                o_norm = orig["settings"][setting]["cohorts"]["test/normal"]["contrasts"][f"{name}_vs_tariff"]["adjusted_bill_mean_delta"]
                orig_str = f"  [8ep: norm={o_norm['mean']:+.4f}, spk={o_spk['mean']:+.4f}]"
            print(
                f"  {name:28s}: norm={c_norm['mean']:+.4f}±{c_norm['sd']:.4f}, "
                f"spk={c_spk['mean']:+.4f}±{c_spk['sd']:.4f}, p90={c_p90['mean']:+.4f}±{c_p90['sd']:.4f}{orig_str}"
            )
        print("  Milestone trajectory (lambda_positive_reserve_on, test spike adj_mean vs tariff):")
        for snap in st["milestones"]["lambda_positive_reserve_on"]:
            print(
                f"    ep={snap['epoch']:2d}: val={snap['validation_score']['mean']:.4f}, "
                f"norm_diff={snap['test_normal_adj_mean']['mean'] - t_norm:+.4f}, "
                f"spk_diff={snap['test_spike_adj_mean']['mean'] - t_spk:+.4f}, "
                f"Q_entries={snap['q_entries']['mean']:.0f}"
            )
        print(f"  OOD ($0.75/kWh) idle audit: {st['ood_audit']}")


if __name__ == "__main__":
    main()
