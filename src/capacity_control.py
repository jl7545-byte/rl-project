"""Post-hoc capacity comparison with matched initial SoC and fixed rule thresholds."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from .controllers import TariffRule, perfect_foresight, rollout
from .evaluate import _cohorts, _write_json, quantile
from .scenarios import ALERT_HOURS, Scenario, build_manifest, generate_split
from .train import BATTERY


CAPACITIES = {"6_kwh": BATTERY, "3_5_kwh": replace(BATTERY, capacity_kwh=3.5)}
TARIFF = TariffRule(charge_below=0.15, discharge_above=0.25)
# Chosen on validation for the original smaller battery and fixed for both arms.
RESERVE = replace(TARIFF, reserve_kwh=3.5)


def compare(days: tuple[Scenario, ...]) -> tuple[dict, list[dict]]:
    if not days or len({day.day_id for day in days}) != len(days):
        raise ValueError("The comparison requires at least one uniquely identified day.")
    records = []
    buckets: dict[str, dict[str, list[dict]]] = {}
    for day in days:
        cohorts = _cohorts(day)
        for label, config in CAPACITIES.items():
            tariff, tariff_history = rollout(day.hours, TARIFF, config)
            reserve, reserve_history = rollout(day.hours, RESERVE, config)
            if tariff_history[:ALERT_HOURS[0]] != reserve_history[:ALERT_HOURS[0]]:
                raise RuntimeError(f"Rules differ before the alert window: {day.day_id}")
            plan = perfect_foresight(day.hours, config)
            oracle, _ = rollout(day.hours, lambda obs, _: plan.actions[obs.hour], config)
            if (abs(oracle.operating_cost - plan.operating_cost) > 1e-8
                    or oracle.operating_cost > min(tariff.operating_cost, reserve.operating_cost) + 1e-8):
                raise RuntimeError(f"Invalid oracle cost: {day.day_id}")
            record = {
                "day_id": day.day_id, "split": day.split, "variant": day.variant.value,
                "event": day.event.value, "alert": day.hours[ALERT_HOURS[0]].alert.value, "capacity": label,
                "before_alert_soc_kwh": tariff_history[ALERT_HOURS[0]].observation.soc_kwh,
                "before_spike_tariff_soc_kwh": tariff_history[ALERT_HOURS[-1] + 1].observation.soc_kwh,
                "before_spike_reserve_soc_kwh": reserve_history[ALERT_HOURS[-1] + 1].observation.soc_kwh,
                **{f"{name}_{metric}": getattr(result, metric)
                   for name, result in (("tariff", tariff), ("reserve", reserve), ("oracle", oracle))
                   for metric in ("adjusted_bill", "operating_cost")},
            }
            records.append(record)
            for cohort in cohorts:
                buckets.setdefault(cohort, {}).setdefault(label, []).append(record)

    summary = {}
    for cohort, arms in buckets.items():
        large, small = (arms[key] for key in CAPACITIES)
        pairs = tuple(zip(large, small, strict=True))
        if any(a["day_id"] != b["day_id"] for a, b in pairs):
            raise RuntimeError(f"Capacity arms are not aligned: {cohort}")
        stats = {}
        for label, rows in arms.items():
            tariff_bills = [row["tariff_adjusted_bill"] for row in rows]
            reserve_bills = [row["reserve_adjusted_bill"] for row in rows]
            stats[label] = {
                "tariff_adjusted_bill_mean": mean(tariff_bills),
                "reserve_adjusted_bill_mean": mean(reserve_bills),
                "reserve_vs_tariff_mean": mean(r - t for r, t in zip(reserve_bills, tariff_bills, strict=True)),
                "reserve_vs_tariff_p90": quantile(reserve_bills, 0.9) - quantile(tariff_bills, 0.9),
                "tariff_minus_oracle_operating_cost_mean": mean(
                    r["tariff_operating_cost"] - r["oracle_operating_cost"] for r in rows),
                "before_alert_soc_kwh_mean": mean(r["before_alert_soc_kwh"] for r in rows),
                "before_spike_extra_reserve_kwh_mean": mean(
                    r["before_spike_reserve_soc_kwh"] - r["before_spike_tariff_soc_kwh"] for r in rows),
            }
        summary[cohort] = {
            "n_days": len(pairs), "by_capacity": stats,
            "small_minus_large_reserve_effect_mean": mean(
                (b["reserve_adjusted_bill"] - b["tariff_adjusted_bill"])
                - (a["reserve_adjusted_bill"] - a["tariff_adjusted_bill"]) for a, b in pairs),
        }
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("scenario_manifest.json"))
    args = parser.parse_args()
    manifest = build_manifest()
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Generated scenario data does not match the frozen manifest.")
    summary, records = compare(generate_split("test") + generate_split("stress"))
    args.out.mkdir(parents=True, exist_ok=True)
    temp = args.out / "capacity_control.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temp.replace(args.out / "capacity_control.csv")
    _write_json(args.out / "capacity_control.json", {
        "battery": {name: asdict(config) for name, config in CAPACITIES.items()},
        "rules": {"tariff": asdict(TARIFF), "reserve": asdict(RESERVE)},
        "manifest": manifest, "cohorts": summary,
    })
    print(f"Compared {len(records) // len(CAPACITIES)} matched traces at two capacities (three controllers each).")


if __name__ == "__main__":
    main()
