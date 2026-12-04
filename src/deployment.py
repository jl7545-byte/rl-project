"""Post-hoc deployment safeguard on a separately frozen price-shock pool."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, stdev

from .controllers import Policy, rollout
from .env import Observation, feasible_actions
from .evaluate import EPOCHS, SEEDS, SETTINGS, _write_json, paired_delta
from .sarsa import PRICE_BINS, Sarsa
from .scenarios import (
    SPIKE_HOURS, Event, Scenario, SplitSpec, Variant, _json_bytes,
    build_manifest, generate_scenarios, generate_split,
)
from .train import restore_policies


DEPLOYMENT_SPLIT = SplitSpec("deployment", 505, 500)
STRESS_PRICE = 0.75
PRICE_EVENTS = (Event.PRICE, Event.JOINT)


def price_bin(price_per_kwh: float) -> int:
    return bisect_right(PRICE_BINS, price_per_kwh)


def training_price_bins() -> frozenset[int]:
    return frozenset(price_bin(h.price_per_kwh) for d in generate_split("train") for h in d.hours)


@dataclass(frozen=True)
class PriceSupportFallback:
    learned: Policy
    tariff: Policy
    supported_bins: frozenset[int]

    def triggered(self, obs: Observation) -> bool:
        return price_bin(obs.inputs.price_per_kwh) not in self.supported_bins

    def __call__(self, obs: Observation, actions: tuple[float, ...]) -> float:
        return (self.tariff if self.triggered(obs) else self.learned)(obs, actions)


def deployment_days() -> tuple[Scenario, ...]:
    pairs = []
    for day in generate_scenarios(DEPLOYMENT_SPLIT):
        strong = tuple(
            replace(h, price_per_kwh=STRESS_PRICE) if i in SPIKE_HOURS and day.event in PRICE_EVENTS else h
            for i, h in enumerate(day.hours)
        )
        pairs.extend((day, replace(day, variant=Variant.STRONG_SPIKE, hours=strong,
                                   day_id=f"{day.base_day_id}/{Variant.STRONG_SPIKE.value}")))
    return tuple(pairs)


def deployment_manifest(days: tuple[Scenario, ...], support: frozenset[int]) -> dict:
    digest = hashlib.sha256()
    for day in days:
        digest.update(_json_bytes([day.day_id, day.event.value, [
            [h.price_per_kwh, h.load_kwh, h.alert.value] for h in day.hours
        ]]) + b"\n")
    return {
        "protocol": "post-hoc-price-bin-fallback-v1", "split": DEPLOYMENT_SPLIT.name,
        "seed": DEPLOYMENT_SPLIT.seed, "base_days": DEPLOYMENT_SPLIT.days,
        "episodes": len(days), "sha256": digest.hexdigest(), "stress_price_per_kwh": STRESS_PRICE,
        "price_bin_edges": list(PRICE_BINS), "training_price_bins": sorted(support),
    }


def _result(day, battery, original, tariff, support, tariff_cost):
    wrapper = PriceSupportFallback(original, tariff, support)
    baseline, old = rollout(day.hours, original, battery)
    hybrid, new = rollout(day.hours, wrapper, battery)
    triggered = [k for k, item in enumerate(new) if wrapper.triggered(item.observation)]
    if not triggered and old != new:
        raise RuntimeError(f"Fallback modified a supported-only trajectory: {day.day_id}")
    return {
        "day_id": day.day_id, "event": day.event.value, "variant": day.variant.value,
        "original_adjusted_bill": baseline.adjusted_bill, "fallback_adjusted_bill": hybrid.adjusted_bill,
        "tariff_adjusted_bill": tariff_cost.adjusted_bill,
        "original_operating_cost": baseline.operating_cost, "fallback_operating_cost": hybrid.operating_cost,
        "tariff_operating_cost": tariff_cost.operating_cost,
        "triggered_hours": len(triggered),
        "original_idle_at_trigger": sum(old[k].action_kwh == 0 for k in triggered),
        "fallback_idle_at_trigger": sum(new[k].action_kwh == 0 for k in triggered),
        "no_feasible_discharge_at_trigger": sum(
            not any(a < 0 for a in feasible_actions(new[k].observation, battery)) for k in triggered),
    }


def _cohorts(row: dict) -> tuple[str, ...]:
    if row["variant"] == Variant.STANDARD.value:
        return ("standard",)
    if row["event"] in (Event.PRICE.value, Event.JOINT.value):
        return ("strong_price",)
    return ("unchanged_price_control",)


def _stats(by_seed: list[list[dict]]) -> dict:
    def extract(rows, policy):
        return [{"day_id": row["day_id"], "adjusted_bill": row[f"{policy}_adjusted_bill"],
                 "operating_cost": row[f"{policy}_operating_cost"]} for row in rows]

    contrasts = {}
    for reference in ("original", "tariff"):
        items = [paired_delta(extract(rows, "fallback"), extract(rows, reference)) for rows in by_seed]
        contrasts[f"fallback_vs_{reference}"] = {
            key: {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0, "by_seed": values}
            for key in items[0] for values in [[item[key] for item in items]]
        }
    return {"days_per_seed": len(by_seed[0]), "contrasts": contrasts, **{
        key: sum(row[key] for rows in by_seed for row in rows)
        for key in ("triggered_hours", "original_idle_at_trigger", "fallback_idle_at_trigger",
                    "no_feasible_discharge_at_trigger")
    }}


def evaluate(root: Path, days: tuple[Scenario, ...], support: frozenset[int], original_manifest: dict):
    records, summary = [], {}
    for setting, config in SETTINGS.items():
        by_group: dict[str, dict[str, list[list[dict]]]] = {}
        rule_results = {}
        for seed in SEEDS:
            path = root / "checkpoints" / f"{setting}-seed{seed}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            artifact = payload["artifact"]
            battery, policies = restore_policies(artifact)
            if (payload["manifest"] != original_manifest or battery != config
                    or artifact["seed"] != seed or artifact["epochs"] != EPOCHS):
                raise ValueError(f"Incompatible original checkpoint: {path}")
            tariff = policies["tariff"]
            if tariff not in rule_results:
                rule_results[tariff] = [rollout(day.hours, tariff, battery)[0] for day in days]
            for group, policy in policies.items():
                if not isinstance(policy, Sarsa):
                    continue
                per_cohort: dict[str, list[dict]] = {}
                for day, cost in zip(days, rule_results[tariff], strict=True):
                    row = {"setting": setting, "seed": seed, "group": group,
                           **_result(day, battery, policy, tariff, support, cost)}
                    records.append(row)
                    for cohort in _cohorts(row):
                        per_cohort.setdefault(cohort, []).append(row)
                for cohort, rows in per_cohort.items():
                    by_group.setdefault(group, {}).setdefault(cohort, []).append(rows)
        summary[setting] = {group: {cohort: _stats(rows) for cohort, rows in cohorts.items()}
                            for group, cohorts in by_group.items()}
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--original-manifest", type=Path, default=Path("scenario_manifest.json"))
    parser.add_argument("--manifest", type=Path, default=Path("deployment_manifest.json"))
    parser.add_argument("--freeze-only", action="store_true", help="Write the new manifest without running policies.")
    args = parser.parse_args()
    original_manifest = build_manifest()
    if original_manifest != json.loads(args.original_manifest.read_text(encoding="utf-8")):
        parser.error("Original scenarios no longer match their manifest.")
    days, support = deployment_days(), training_price_bins()
    manifest = deployment_manifest(days, support)
    if args.freeze_only:
        with args.manifest.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(manifest, file, indent=2, sort_keys=True)
            file.write("\n")
        print(f"Frozen {manifest['episodes']} new episodes before evaluation.")
        return
    if not args.manifest.exists() or manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Deployment scenarios do not match a frozen manifest; run --freeze-only first.")
    summary, records = evaluate(args.results, days, support, original_manifest)
    temp = args.results / "deployment_comparison.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temp.replace(args.results / "deployment_comparison.csv")
    _write_json(args.results / "deployment_comparison.json",
                {"manifest": manifest, "seeds": SEEDS, "settings": summary})
    print(f"Evaluated {len(records)} paired SARSA/fallback episodes without retraining.")


if __name__ == "__main__":
    main()
