"""Fit the SARSA 2×2 ablation, using only training and validation scenarios."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from .controllers import Policy, TariffRule, idle_policy, perfect_foresight, rollout
from .env import BatteryConfig
from .sarsa import ReserveReward, Sarsa, TrainingPoint, train
from .scenarios import Event, Scenario, VERSION, generate_split


TRACE_LAMBDA = 0.6
ALPHAS = (0.08, 0.16)
RESERVE_CANDIDATES = (ReserveReward(2.5, 0.04), ReserveReward(3.5, 0.10))
RULE_FLOORS = (1.5, 2.5, 3.5)
BATTERY = BatteryConfig()
ARTIFACT_VERSION = 1


def validation_score(days: tuple[Scenario, ...], costs: list[float]) -> float:
    """Equal weight on normal and spike days, in units of operating cost."""
    normal, spikes = [], []
    for day, cost in zip(days, costs, strict=True):
        (normal if day.event is Event.NORMAL else spikes).append(cost)
    return 0.5 * (mean(normal) + mean(spikes))


def _policy_score(days: tuple[Scenario, ...], policy: Policy, battery: BatteryConfig) -> float:
    return validation_score(days, [rollout(day.hours, policy, battery)[0].operating_cost for day in days])


def _select_rules(days: tuple[Scenario, ...], battery: BatteryConfig) -> tuple[TariffRule, TariffRule, dict[str, float]]:
    tariff_candidates = (
        TariffRule(charge, discharge) for charge in (0.15, 0.20) for discharge in (0.25, 0.45)
    )
    tariff_score, tariff = min(((_policy_score(days, rule, battery), rule) for rule in tariff_candidates),
                               key=lambda pair: pair[0])
    reserve_candidates = (replace(tariff, reserve_kwh=floor) for floor in RULE_FLOORS)
    reserve_score, reserve = min(((_policy_score(days, rule, battery), rule) for rule in reserve_candidates),
                                 key=lambda pair: pair[0])
    return tariff, reserve, {"idle": _policy_score(days, idle_policy, battery), "tariff": tariff_score,
                             "reserve_rule": reserve_score}


def fit_ablation(
    seed: int, epochs: int, *, oracle_validation: bool = True, battery: BatteryConfig = BATTERY,
) -> dict:
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    train_days = generate_split("train")
    val_days = generate_split("validation")
    tariff, reserve_rule, baseline_scores = _select_rules(val_days, battery)
    if oracle_validation:
        baseline_scores["perfect_foresight"] = validation_score(
            val_days, [perfect_foresight(day.hours, battery).operating_cost for day in val_days],
        )

    def fit(alpha: float, trace: float, reward: ReserveReward) -> tuple[float, Sarsa, tuple[TrainingPoint, ...]]:
        agent, curve = train(train_days, seed=seed, epochs=epochs, alpha=alpha,
                             trace_lambda=trace, reserve=reward, config=battery)
        return _policy_score(val_days, agent, battery), agent, curve

    lambdas = (0.0, TRACE_LAMBDA)
    off = {alpha: [fit(alpha, trace, ReserveReward()) for trace in lambdas] for alpha in ALPHAS}
    alpha = min(ALPHAS, key=lambda a: mean(fit_result[0] for fit_result in off[a]))
    on = {reward: [fit(alpha, trace, reward) for trace in lambdas] for reward in RESERVE_CANDIDATES}
    reward = min(RESERVE_CANDIDATES, key=lambda r: mean(fit_result[0] for fit_result in on[r]))

    groups = {}
    for shaping, fits in (("off", off[alpha]), ("on", on[reward])):
        for label, (score, policy, curve) in zip(("zero", "positive"), fits, strict=True):
            name = f"lambda_{label}_reserve_{shaping}"
            groups[name] = {
                "trace_lambda": policy.trace_lambda,
                "reserve": asdict(reward if shaping == "on" else ReserveReward()),
                "validation_score": score,
                "curve": [asdict(point) for point in curve],
                "q": [[list(state), action, value] for (state, action), value in sorted(policy.q.items())],
            }
    return {
        "artifact_version": ARTIFACT_VERSION, "scenario_version": VERSION,
        "seed": seed, "epochs": epochs, "alpha": alpha, "battery": asdict(battery),
        "baselines": {"tariff": asdict(tariff), "reserve_rule": asdict(reserve_rule)},
        "baseline_validation_scores": baseline_scores,
        "selection_scores": {
            "alpha": [{"alpha": a, "score": mean(result[0] for result in off[a])} for a in ALPHAS],
            "reserve": [{**asdict(r), "score": mean(result[0] for result in on[r])} for r in RESERVE_CANDIDATES],
        },
        "groups": groups,
    }


def restore_policies(artifact: dict) -> tuple[BatteryConfig, dict[str, Policy]]:
    if artifact["artifact_version"] != ARTIFACT_VERSION or artifact["scenario_version"] != VERSION:
        raise ValueError("Incompatible checkpoint version.")
    policies: dict[str, Policy] = {"idle": idle_policy}
    policies.update({name: TariffRule(**params) for name, params in artifact["baselines"].items()})
    for name, group in artifact["groups"].items():
        agent = Sarsa(artifact["alpha"], group["trace_lambda"])
        agent.q.update({(tuple(state), action): value for state, action, value in group["q"]})
        policies[name] = agent
    return BatteryConfig(**artifact["battery"]), policies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-oracle-validation", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory.")
    artifact = fit_ablation(args.seed, args.epochs, oracle_validation=not args.skip_oracle_validation)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(artifact, file, sort_keys=True, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    print(f"Saved seed {args.seed}, {args.epochs} epochs to {args.output}")
    for name, score in artifact["baseline_validation_scores"].items():
        print(f"{name}: validation operating-cost score {score:.4f}")
    for name, group in artifact["groups"].items():
        print(f"{name}: validation operating-cost score {group['validation_score']:.4f}")


if __name__ == "__main__":
    main()
