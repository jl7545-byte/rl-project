"""Reproduce the paired five-seed battery experiments from the frozen scenarios."""

import argparse
import csv
import gzip
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

from .controllers import perfect_foresight, rollout
from .env import Alert
from .scenarios import Event, Variant, build_manifest, generate_split
from .train import ARTIFACT_VERSION, BATTERY, fit_ablation, restore_policies


SEEDS = (11, 23, 37, 53, 71)
EPOCHS = 8
SETTINGS = {
    "main": BATTERY,
    # Declared after validation showed zero oracle headroom, before test evaluation.
    "small_battery": replace(BATTERY, capacity_kwh=3.5, initial_soc_kwh=1.5),
}
ORACLE = "perfect_foresight"
CONTRASTS = {
    "reserve_rule_vs_tariff": ("reserve_rule", "tariff"),
    **{
        f"reserve_at_lambda_{trace}": (f"lambda_{trace}_reserve_on", f"lambda_{trace}_reserve_off")
        for trace in ("zero", "positive")
    },
    **{
        f"trace_with_reserve_{reserve}": (f"lambda_positive_reserve_{reserve}", f"lambda_zero_reserve_{reserve}")
        for reserve in ("off", "on")
    },
}


def _write_json(path: Path, data: object) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _checkpoint(setting: str, seed: int, output: Path, manifest: dict) -> dict:
    path = output / f"{setting}-seed{seed}.json"
    if path.exists():
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        artifact = checkpoint["artifact"]
        battery, _ = restore_policies(artifact)
        if (checkpoint["manifest"] != manifest or battery != SETTINGS[setting]
                or artifact["seed"] != seed or artifact["epochs"] != EPOCHS):
            raise ValueError(f"Checkpoint does not match the declared experiment: {path}")
        return artifact
    artifact = fit_ablation(seed, EPOCHS, battery=SETTINGS[setting], oracle_validation=False)
    _write_json(path, {"manifest": manifest, "artifact": artifact})
    return artifact


def quantile(values: list[float], q: float) -> float:
    """Linear interpolation between adjacent order statistics (type 7)."""
    ordered = sorted(values)
    index = q * (len(ordered) - 1)
    lower = int(index)
    return ordered[lower] + (index - lower) * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])


def _stats(values: list[float]) -> dict:
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else 0.0, "by_seed": values}


def _metrics(records: list[dict]) -> dict:
    bills = [row["adjusted_bill"] for row in records]
    return {
        "bill_mean": mean(row["bill"] for row in records),
        "adjusted_bill_mean": mean(bills), "adjusted_bill_p90": quantile(bills, 0.9),
        "operating_cost_mean": mean(row["operating_cost"] for row in records),
        "peak_grid_import_kw_mean": mean(row["peak_grid_import_kw"] for row in records),
        "throughput_kwh_mean": mean(row["throughput_kwh"] for row in records),
        "violations_total": sum(row["violations"] for row in records),
    }


def paired_delta(candidate: list[dict], reference: list[dict]) -> dict:
    left = {row["day_id"]: row for row in candidate}
    right = {row["day_id"]: row for row in reference}
    if len(left) != len(candidate) or len(right) != len(reference) or left.keys() != right.keys():
        raise ValueError("Paired comparisons require exactly one result per matching day.")
    x = [row["adjusted_bill"] for row in left.values()]
    y = [right[key]["adjusted_bill"] for key in left]
    return {
        "adjusted_bill_mean_delta": mean(a - b for a, b in zip(x, y, strict=True)),
        "adjusted_bill_p90_delta": quantile(x, 0.9) - quantile(y, 0.9),
        "operating_cost_mean_delta": mean(row["operating_cost"] - right[key]["operating_cost"]
                                         for key, row in left.items()),
    }


def _aggregate(items: list[dict]) -> dict:
    return {key: _stats([item[key] for item in items]) for key in items[0]}


def _row(setting, seed, day, policy, verdict) -> dict:
    return {
        "setting": setting, "seed": seed, "split": day.split, "variant": day.variant.value,
        "day_id": day.day_id, "base_day_id": day.base_day_id, "event": day.event.value,
        "alert": day.hours[16].alert.value, "policy": policy, **asdict(verdict),
        "adjusted_bill": verdict.adjusted_bill, "operating_cost": verdict.operating_cost, "violations": 0,
    }


def _cohorts(day) -> list[str]:
    if day.split == "stress":
        group = f"stress/{day.variant.value}"
        return [group, f"{group}/normal" if day.event is Event.NORMAL else f"{group}/spike"]
    alerted = day.hours[16].alert is Alert.ALERT
    if day.event is Event.NORMAL:
        return ["test/all", "test/normal", "test/false_alarm" if alerted else "test/true_negative"]
    return ["test/all", "test/spike", f"test/{day.event.value}",
            "test/true_alert" if alerted else "test/missed_alert"]


def _evaluate(setting, artifacts, days, writer):
    battery = SETTINGS[setting]
    # Predefined example: first correctly alerted joint-spike day (not the largest effect).
    example = next((day for day in days if day.split == "test" and day.event is Event.JOINT
                    and day.hours[16].alert is Alert.ALERT), None)
    example_traces = {}
    oracle = {}
    for day in days:
        plan = perfect_foresight(day.hours, battery)
        result, history = rollout(day.hours, lambda obs, _: plan.actions[obs.hour], battery)
        if abs(result.operating_cost - plan.operating_cost) > 1e-8:
            raise RuntimeError(f"Oracle replay differs from Bellman objective: {day.day_id}")
        oracle[day.day_id] = result
        if day == example:
            example_traces[ORACLE] = _trace(history)

    seed_results = []
    for seed, artifact in zip(SEEDS, artifacts, strict=True):
        _, policies = restore_policies(artifact)
        by_cohort = {}
        for day in days:
            rows = {ORACLE: _row(setting, seed, day, ORACLE, oracle[day.day_id])}
            for name, policy in policies.items():
                result, history = rollout(day.hours, policy, battery)
                if result.operating_cost < oracle[day.day_id].operating_cost - 1e-8:
                    raise RuntimeError(f"Online policy beats same-objective oracle: {setting}/{seed}/{day.day_id}/{name}")
                rows[name] = _row(setting, seed, day, name, result)
                if seed == SEEDS[0] and day == example:
                    example_traces[name] = _trace(history)
            for row in rows.values():
                writer.writerow(row)
            for cohort in _cohorts(day):
                bucket = by_cohort.setdefault(cohort, {})
                for name, row in rows.items():
                    bucket.setdefault(name, []).append(row)

        per_seed = {}
        for cohort, policies in by_cohort.items():
            contrasts = {f"{name}_vs_tariff": (name, "tariff") for name in policies if name != "tariff"}
            contrasts.update(CONTRASTS)
            per_seed[cohort] = {
                "n_days": len(policies["tariff"]),
                "metrics": {name: _metrics(rows) for name, rows in policies.items()},
                "contrasts": {label: paired_delta(policies[a], policies[b]) for label, (a, b) in contrasts.items()},
            }
        # Match stress variants by base day, not the variant-specific episode identifier.
        for subset in ("normal", "spike"):
            base = by_cohort[f"stress/{Variant.STANDARD.value}/{subset}"]
            for variant in (Variant.STRONG_SPIKE, Variant.NOISY_ALERT):
                changed = by_cohort[f"stress/{variant.value}/{subset}"]
                label = f"stress_effect/{variant.value}/{subset}"
                per_seed[label] = {"n_days": len(base["tariff"]), "metrics": {}, "contrasts": {
                    name: paired_delta([dict(row, day_id=row["base_day_id"]) for row in rows],
                                       [dict(row, day_id=row["base_day_id"]) for row in base[name]])
                    for name, rows in changed.items()
                }}
        seed_results.append(per_seed)
    summary = {
        cohort: {
            "n_days": data["n_days"],
            **{group: {name: _aggregate([seed[cohort][group][name] for seed in seed_results])
                       for name in data[group]} for group in ("metrics", "contrasts")},
        }
        for cohort, data in seed_results[0].items()
    }
    return summary, {"day_id": example.day_id, "policies": example_traces} if example else None


def _trace(history) -> list[dict]:
    return [{"hour": record.observation.hour, "soc_after_kwh": record.next_soc_kwh,
             "price_per_kwh": record.observation.inputs.price_per_kwh,
             "load_kwh": record.observation.inputs.load_kwh,
             "alert": record.observation.inputs.alert.value, "action_kwh": record.action_kwh}
            for record in history]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--manifest", type=Path, default=Path("scenario_manifest.json"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    manifest = build_manifest()
    if manifest != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Generated scenario data does not match the frozen manifest.")
    checkpoint_dir = args.out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(_checkpoint, setting, seed, checkpoint_dir, manifest): (setting, seed)
                   for setting in SETTINGS for seed in SEEDS}
        for job in as_completed(pending):
            setting, seed = pending[job]
            artifacts[setting, seed] = job.result()
            print(f"Ready {setting}, seed {seed}", flush=True)

    days = generate_split("test") + generate_split("stress")
    fields = ("setting seed split variant day_id base_day_id event alert policy bill terminal_adjustment "
              "wear_cost throughput_kwh peak_grid_import_kw final_soc_kwh adjusted_bill operating_cost violations").split()
    summary = {"seeds": SEEDS, "epochs": EPOCHS, "artifact_version": ARTIFACT_VERSION,
               "manifest": manifest, "settings": {}}
    traces = {}
    temp = args.out / "episodes.csv.gz.tmp"
    with temp.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for setting, battery in SETTINGS.items():
                fits = [artifacts[setting, seed] for seed in SEEDS]
                cohorts, traces[setting] = _evaluate(setting, fits, days, writer)
                summary["settings"][setting] = {"battery": asdict(battery), "cohorts": cohorts, "training": [
                    {"seed": fit["seed"], "alpha": fit["alpha"], "baselines": fit["baselines"], "groups": {
                        group: {key: value for key, value in data.items() if key != "q"}
                        for group, data in fit["groups"].items()
                    }} for fit in fits
                ]}
                print(f"Evaluated {setting}: {len(days)} paired traces × {len(SEEDS)} seeds", flush=True)
    temp.replace(args.out / "episodes.csv.gz")
    _write_json(args.out / "traces.json", traces)
    _write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
