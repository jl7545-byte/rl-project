"""Capacity-only RL comparison (matched s0 = 3.0 kWh) for 50-epoch SARSA and Continuous Double DQN."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

from .capacity_control import RESERVE, TARIFF
from .controllers import Policy, perfect_foresight, rollout
from .dqn import DEFAULT_EPOCHS as DQN_EPOCHS, _eval_rows, _metrics, train_dqn
from .evaluate import SEEDS, _write_json, paired_delta
from .sarsa import ReserveReward
from .sarsa_convergence import ARM_SPECS, EPOCHS as SARSA_EPOCHS, _train_with_snapshots
from .scenarios import Event, Variant, build_manifest, generate_split
from .train import ALPHAS, BATTERY, RESERVE_CANDIDATES, TRACE_LAMBDA, validation_score


MATCHED_SMALL = replace(BATTERY, capacity_kwh=3.5, initial_soc_kwh=3.0)
MATCHED_LARGE = replace(BATTERY, capacity_kwh=6.0, initial_soc_kwh=3.0)


def _run_seed(seed: int, sarsa_epochs: int, dqn_epochs: int) -> dict:
    battery = MATCHED_SMALL
    train_days = generate_split("train")
    val_days = generate_split("validation")
    test_days = generate_split("test")
    stress_days = generate_split("stress")

    # 1) 50-epoch SARSA with exact same validation selection protocol (test never touched for selection).
    lambdas = (0.0, TRACE_LAMBDA)
    off_cands = {}
    for alpha in ALPHAS:
        off_cands[alpha] = []
        for lam in lambdas:
            agent, _, _ = _train_with_snapshots(
                train_days, val_days, None,
                seed=seed, epochs=sarsa_epochs, alpha=alpha, trace_lambda=lam,
                reserve=ReserveReward(), battery=battery, milestones=(),
            )
            vrows = _eval_rows(val_days, agent, battery)
            off_cands[alpha].append((validation_score(val_days, [r["operating_cost"] for r in vrows]), agent))
    best_alpha = min(ALPHAS, key=lambda a: mean(item[0] for item in off_cands[a]))

    on_cands = {}
    for reward in RESERVE_CANDIDATES:
        on_cands[reward] = []
        for lam in lambdas:
            agent, _, _ = _train_with_snapshots(
                train_days, val_days, None,
                seed=seed, epochs=sarsa_epochs, alpha=best_alpha, trace_lambda=lam,
                reserve=reward, battery=battery, milestones=(),
            )
            vrows = _eval_rows(val_days, agent, battery)
            on_cands[reward].append((validation_score(val_days, [r["operating_cost"] for r in vrows]), agent))
    best_sarsa_reward = min(RESERVE_CANDIDATES, key=lambda r: mean(item[0] for item in on_cands[r]))

    sarsa_agents = {
        "sarsa_lambda_zero_reserve_off": off_cands[best_alpha][0][1],
        "sarsa_lambda_positive_reserve_off": off_cands[best_alpha][1][1],
        "sarsa_lambda_zero_reserve_on": on_cands[best_sarsa_reward][0][1],
        "sarsa_lambda_positive_reserve_on": on_cands[best_sarsa_reward][1][1],
    }

    # 2) 20-epoch Continuous Double DQN (unshaped + validation-selected reserve-shaped).
    dqn_off, _, _ = train_dqn(
        train_days, val_days,
        seed=seed, epochs=dqn_epochs, reserve=ReserveReward(), battery=battery,
    )
    dqn_on_cands = []
    for reward in RESERVE_CANDIDATES:
        pol, curve, _ = train_dqn(
            train_days, val_days,
            seed=seed, epochs=dqn_epochs, reserve=reward, battery=battery,
        )
        dqn_on_cands.append((curve[-1]["best_val_score"], reward, pol))
    _, best_dqn_reward, dqn_on = min(dqn_on_cands, key=lambda item: item[0])

    policies: dict[str, Policy] = {
        "tariff": TARIFF,
        "reserve_rule": RESERVE,
        **sarsa_agents,
        "dqn_reserve_off": dqn_off,
        "dqn_reserve_on": dqn_on,
    }

    cohorts = {
        "test/all": test_days,
        "test/normal": tuple(d for d in test_days if d.event is Event.NORMAL),
        "test/spike": tuple(d for d in test_days if d.event is not Event.NORMAL),
        "stress/strong_spike/spike": tuple(
            d for d in stress_days if d.variant is Variant.STRONG_SPIKE and d.event is not Event.NORMAL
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
        eval_out[cname] = {"n_days": len(cdays), "metrics": metrics, "contrasts": contrasts}

    return {
        "seed": seed,
        "sarsa_alpha": best_alpha,
        "sarsa_reserve": asdict(best_sarsa_reward),
        "dqn_reserve": asdict(best_dqn_reward),
        "cohorts": eval_out,
    }


def _stat(values: list[float]) -> dict:
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0, "by_seed": values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--sarsa-epochs", type=int, default=SARSA_EPOCHS)
    parser.add_argument("--dqn-epochs", type=int, default=DQN_EPOCHS)
    parser.add_argument("--manifest", type=Path, default=Path("scenario_manifest.json"))
    args = parser.parse_args()

    manifest = build_manifest()
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Scenario data does not match the frozen manifest.")

    jobs_by_seed = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_seed, seed, args.sarsa_epochs, args.dqn_epochs): seed
            for seed in SEEDS
        }
        for fut in as_completed(futures):
            seed = futures[fut]
            jobs_by_seed[seed] = fut.result()
            print(f"Finished matched capacity-only RL (3.5 kWh, s0=3.0), seed {seed}", flush=True)

    seed_jobs = [jobs_by_seed[s] for s in SEEDS]
    test_days = generate_split("test")
    oracle_rows = []
    for d in test_days:
        plan = perfect_foresight(d.hours, MATCHED_SMALL)
        res, _ = rollout(d.hours, lambda obs, _: plan.actions[obs.hour], MATCHED_SMALL)
        oracle_rows.append({
            "day_id": d.day_id, "event": d.event.value,
            "adjusted_bill": res.adjusted_bill, "operating_cost": res.operating_cost,
        })
    oracle_metrics = {
        "test/all": _metrics(oracle_rows),
        "test/normal": _metrics([r for r in oracle_rows if r["event"] == Event.NORMAL.value]),
        "test/spike": _metrics([r for r in oracle_rows if r["event"] != Event.NORMAL.value]),
    }

    cohorts_agg = {}
    for cname in seed_jobs[0]["cohorts"]:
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

    # Include matched 6 kWh reference summary from existing sarsa_convergence.json & dqn_results.json if present.
    ref_6kwh = {}
    sc_path = args.out / "sarsa_convergence.json"
    dqn_path = args.out / "dqn_results.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text(encoding="utf-8"))["settings"]["main"]["cohorts"]
        ref_6kwh["sarsa_50ep"] = {
            c: {
                k: sc[c]["contrasts"][k]
                for k in (f"{a}_vs_tariff" for a, _, _ in ARM_SPECS)
            }
            for c in ("test/all", "test/normal", "test/spike", "stress/strong_spike/spike")
        }
    if dqn_path.exists():
        dq = json.loads(dqn_path.read_text(encoding="utf-8"))["settings"]["main"]["cohorts"]
        ref_6kwh["dqn_20ep"] = {
            c: {
                k: dq[c]["contrasts"][k]
                for k in ("dqn_reserve_off_vs_tariff", "dqn_reserve_on_vs_tariff")
            }
            for c in ("test/all", "test/normal", "test/spike", "stress/strong_spike/spike")
        }

    output = {
        "protocol": "capacity-only-rl-control-v1",
        "seeds": list(SEEDS),
        "sarsa_epochs": args.sarsa_epochs,
        "dqn_epochs": args.dqn_epochs,
        "matched_small_battery": asdict(MATCHED_SMALL),
        "matched_large_battery": asdict(MATCHED_LARGE),
        "oracle_small_metrics": oracle_metrics,
        "selected_hyperparams": [
            {
                "seed": j["seed"],
                "sarsa_alpha": j["sarsa_alpha"],
                "sarsa_reserve": j["sarsa_reserve"],
                "dqn_reserve": j["dqn_reserve"],
            }
            for j in seed_jobs
        ],
        "small_3_5_kwh_s0_3": cohorts_agg,
        "large_6_0_kwh_s0_3_reference": ref_6kwh,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    _write_json(args.out / "capacity_control_rl.json", output)

    print("\n=== Capacity-Only RL Control: 3.5 kWh (s0=3.0 kWh) vs 6.0 kWh (s0=3.0 kWh) ===")
    print(f"Oracle (3.5 kWh, s0=3.0): all_op={oracle_metrics['test/all']['operating_cost_mean']:.4f}, "
          f"spike_op={oracle_metrics['test/spike']['operating_cost_mean']:.4f}")
    for cname in ("test/normal", "test/spike", "test/all", "stress/strong_spike/spike"):
        print(f"  [{cname}]")
        c = cohorts_agg[cname]["contrasts"]
        m = cohorts_agg[cname]["metrics"]
        print(f"    tariff      : adj={m['tariff']['adjusted_bill_mean']['mean']:.4f}, op={m['tariff']['operating_cost_mean']['mean']:.4f}")
        for pname in (
            "reserve_rule",
            "sarsa_lambda_zero_reserve_off",
            "sarsa_lambda_positive_reserve_off",
            "sarsa_lambda_zero_reserve_on",
            "sarsa_lambda_positive_reserve_on",
            "dqn_reserve_off",
            "dqn_reserve_on",
        ):
            d_adj = c[f"{pname}_vs_tariff"]["adjusted_bill_mean_delta"]
            d_p90 = c[f"{pname}_vs_tariff"]["adjusted_bill_p90_delta"]
            op_m = m[pname]["operating_cost_mean"]["mean"]
            print(
                f"    {pname:33s}: vsT={d_adj['mean']:+.4f}±{d_adj['sd']:.4f}, "
                f"p90={d_p90['mean']:+.4f}±{d_p90['sd']:.4f}, op={op_m:.4f}"
            )


if __name__ == "__main__":
    main()
