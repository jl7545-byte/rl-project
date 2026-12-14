"""Post-hoc timing sensitivity on independently frozen, paired synthetic days."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .capacity_control import CAPACITIES, RESERVE, TARIFF
from .controllers import perfect_foresight, rollout
from .env import Alert
from .evaluate import _write_json, quantile
from .scenarios import (
    BASE_PRICE, SPIKE_HOURS, DEFAULT_CONFIG, Event, SplitSpec, _json_bytes, _stream, generate_scenarios,
)


TIMING_SPLIT = SplitSpec("timing", 606, 500)


def _shift(day):
    a, _, c = (day.hours[h] for h in (18, 19, 20))
    price_delta = DEFAULT_CONFIG.price_spike if day.event in (Event.PRICE, Event.JOINT) else 0
    load_delta = DEFAULT_CONFIG.load_spike_kwh if day.event in (Event.LOAD, Event.JOINT) else 0
    # 18, 19 and 20 all share the same ordinary tariff; 19 is in both windows.
    hours = day.hours[:18] + (
        replace(a, price_per_kwh=BASE_PRICE[18], load_kwh=a.load_kwh - load_delta),
        day.hours[19],
        replace(c, price_per_kwh=BASE_PRICE[20] + price_delta, load_kwh=c.load_kwh + load_delta),
    ) + day.hours[21:]
    return replace(day, day_id=f"{day.base_day_id}/delayed", hours=hours)


def schedules():
    return tuple(
        (day, _shift(day), _stream(TIMING_SPLIT, index, "onset").random() < 0.5)
        for index, day in enumerate(generate_scenarios(TIMING_SPLIT))
    )


def manifest(pairs):
    hash_ = hashlib.sha256()
    for ordinary, delayed, use_delayed in pairs:
        hash_.update(_json_bytes([ordinary.event.value, use_delayed, *[
            [d.day_id, [[h.price_per_kwh, h.load_kwh, h.alert.value] for h in d.hours]]
            for d in (ordinary, delayed)
        ]]) + b"\n")
    return {
        "protocol": "paired-timing-v1", "seed": TIMING_SPLIT.seed, "base_days": len(pairs),
        "ordinary_hours": list(SPIKE_HOURS), "delayed_hours": [19, 20], "delay_probability": 0.5,
        "sha256": hash_.hexdigest(),
    }


def _summary(rows):
    tariff = [r["tariff_bill"] for r in rows]
    reserve = [r["reserve_bill"] for r in rows]
    return {
        "days": len(rows),
        "mean_delta": mean(r - t for t, r in zip(tariff, reserve, strict=True)),
        "p90_delta": quantile(reserve, 0.9) - quantile(tariff, 0.9),
        "oracle_headroom": mean(r["tariff_cost"] - r["oracle_cost"] for r in rows),
    }


def evaluate(pairs):
    results = {}
    for label, config in CAPACITIES.items():
        by_schedule = {name: [] for name in ("ordinary", "delayed", "randomized")}
        for ordinary, delayed, use_delayed in pairs:
            outcomes = []
            for day in (ordinary, delayed):
                tariff, _ = rollout(day.hours, TARIFF, config)
                reserve, _ = rollout(day.hours, RESERVE, config)
                oracle = perfect_foresight(day.hours, config)
                if oracle.operating_cost > min(tariff.operating_cost, reserve.operating_cost) + 1e-8:
                    raise ValueError(f"Incorrect oracle bound for {day.day_id}")
                outcomes.append({
                    "day_id": day.day_id, "base_day_id": day.base_day_id, "event": day.event.value,
                    "alert": day.hours[16].alert is Alert.ALERT,
                    "tariff_bill": tariff.adjusted_bill, "reserve_bill": reserve.adjusted_bill,
                    "tariff_cost": tariff.operating_cost, "oracle_cost": oracle.operating_cost,
                })
            early, late = outcomes
            by_schedule["ordinary"].append(early)
            by_schedule["delayed"].append(late)
            by_schedule["randomized"].append(late if use_delayed else early)
        results[label] = {
            name: {key: _summary(subset) for key, subset in (
                ("all", rows), ("normal", [r for r in rows if r["event"] == Event.NORMAL.value]),
                ("spike", [r for r in rows if r["event"] != Event.NORMAL.value]),
                ("price_bearing", [r for r in rows if r["event"] in (Event.PRICE.value, Event.JOINT.value)]),
            )} for name, rows in by_schedule.items()
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("timing_manifest.json"))
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    pairs = schedules()
    frozen = manifest(pairs)
    if args.freeze_only:
        with args.manifest.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(frozen, file, indent=2, sort_keys=True)
            file.write("\n")
        return
    if frozen != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Timing scenarios do not match the frozen manifest.")
    args.out.mkdir(parents=True, exist_ok=True)
    _write_json(args.out / "timing_sensitivity.json", {"manifest": frozen, "settings": evaluate(pairs)})


if __name__ == "__main__":
    main()
