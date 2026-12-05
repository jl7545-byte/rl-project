"""Post-hoc capacity by alert information experiment for the fixed reserve rule."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import mean

from .capacity_control import RESERVE, TARIFF
from .controllers import perfect_foresight, rollout
from .env import Alert
from .evaluate import _write_json, quantile
from .scenarios import (
    ALERT_HOURS, DEFAULT_CONFIG, SPIKE_HOURS, Scenario, SplitSpec, _json_bytes, _stream, generate_scenarios,
)
from .train import BATTERY


POOL = SplitSpec("reserve_value", 707, 1500)
CAPACITIES = (3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
ALERT_RATES = ((0.38, 0.38), (0.52, 0.32), (0.66, 0.26), (0.80, 0.20), (0.94, 0.14))
NEGLIGIBLE = 0.01  # dollars/day; descriptive simulation threshold
RESAMPLES = 10_000
BOOTSTRAP_SEED = 7913


def _with_alert(day: Scenario, alert: Alert) -> Scenario:
    return replace(day, hours=tuple(
        replace(hour, alert=alert) if t in ALERT_HOURS else hour for t, hour in enumerate(day.hours)
    ))


def base_days(split=POOL):
    # The latent regime is evaluation metadata, not visible to any controller.
    return tuple(
        (_with_alert(day, Alert.NO_ALERT),
         _stream(split, i, "background").random() < DEFAULT_CONFIG.high_risk_probability)
        for i, day in enumerate(generate_scenarios(split))
    )


def alert_levels():
    p = DEFAULT_CONFIG.high_risk_probability
    hi = DEFAULT_CONFIG.event_probability_high
    lo = DEFAULT_CONFIG.event_probability_low
    spike = p * hi + (1 - p) * lo
    levels = []
    for high, low in ALERT_RATES:
        rate = p * high + (1 - p) * low
        joint = p * high * hi + (1 - p) * low * lo
        levels.append({
            "p_alert_high": high, "p_alert_low": low, "p_alert": rate,
            "spike_risk_gap": 0.0 if high == low else joint / rate - (spike - joint) / (1 - rate),
        })
    return levels


def manifest(days):
    digest = hashlib.sha256()
    for day, high in days:
        digest.update(_json_bytes([day.day_id, high, day.event.value, [
            [h.price_per_kwh, h.load_kwh, h.alert.value] for h in day.hours
        ]]) + b"\n")
    return json.loads(_json_bytes({
        "protocol": "paired-reserve-value-v1",
        "pool": asdict(POOL),
        "scenario_config": asdict(DEFAULT_CONFIG),
        "spike_hours": list(SPIKE_HOURS), "alert_hours": list(ALERT_HOURS),
        "capacities_kwh": CAPACITIES, "battery_base_config": asdict(BATTERY),
        "rules": {"tariff": asdict(TARIFF), "reserve": asdict(RESERVE)},
        "alert_levels": alert_levels(),
        "decision_tolerance": NEGLIGIBLE, "bootstrap_resamples": RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "sha256": digest.hexdigest(),
    }))


def classify(ci95, tolerance=NEGLIGIBLE):
    lo, hi = ci95
    if lo > tolerance:
        return "worthwhile"
    if hi < -tolerance:
        return "harmful"
    if -tolerance <= lo <= hi <= tolerance:
        return "negligible"
    return "inconclusive"


def rule_pairs(days, config):
    """Replay the tariff and forced-alert reserve rules on each fixed trace."""
    for day, high in days:
        tariff, _ = rollout(day.hours, TARIFF, config)
        reserve, _ = rollout(_with_alert(day, Alert.ALERT).hours, RESERVE, config)
        yield day, high, tariff, reserve


def _rollouts(days, capacity):
    config = replace(BATTERY, capacity_kwh=capacity)
    records = []
    for day, high, tariff, reserve in rule_pairs(days, config):
        oracle = perfect_foresight(day.hours, config)
        if oracle.operating_cost > min(tariff.operating_cost, reserve.operating_cost) + 1e-8:
            raise RuntimeError(f"Invalid oracle bound: {day.day_id}, {capacity:g} kWh")
        # With no alert the two rules are identical. Integrate over the binary
        # alert analytically: p(alert | risk) times this forced-alert contrast.
        cost = tariff.operating_cost - reserve.operating_cost
        bill = tariff.adjusted_bill - reserve.adjusted_bill
        records.append((
            cost if high else 0.0, 0.0 if high else cost,
            bill if high else 0.0, 0.0 if high else bill,
            max(0.0, tariff.operating_cost - oracle.operating_cost),
        ))
    return tuple(zip(*records, strict=True))


def _project(components, level, random_level):
    high, low, bill_high, bill_low, _ = components
    ph, pl = level["p_alert_high"], level["p_alert_low"]
    return (
        ph * high + pl * low,
        ph * bill_high + pl * bill_low,
        (ph - random_level["p_alert_high"]) * high + (pl - random_level["p_alert_low"]) * low,
    )


def _summarize(columns, *, resamples=RESAMPLES):
    """Share each whole-day bootstrap draw across capacities, levels and contrasts."""
    n = len(columns[0][0])
    levels = alert_levels()
    centers = [tuple(mean(col) for col in arm) for arm in columns]
    samples = [[] for _ in columns]
    rng = Random(BOOTSTRAP_SEED)
    for _ in range(resamples):
        indexes = rng.choices(range(n), k=n)
        take = itemgetter(*indexes)
        for draws, arm in zip(samples, columns, strict=True):
            draws.append(tuple(sum(take(col)) / n if n > 1 else col[0] for col in arm))

    def interval(center, draws):
        return {"estimate": center, "ci95": [quantile(draws, p) for p in (0.025, 0.975)]}

    result = []
    for center, draws in zip(centers, samples, strict=True):
        cells = []
        for level in levels:
            values = _project(center, level, levels[0])
            series = zip(*(_project(draw, level, levels[0]) for draw in draws), strict=True)
            cell = {name: interval(value, list(series_column)) for name, value, series_column in zip(
                ("operating_savings", "adjusted_bill_savings", "operating_gain_vs_random"),
                values, series, strict=True,
            )}
            cell["classification"] = classify(cell["operating_savings"]["ci95"])
            cells.append(cell)
        result.append({
            "tariff_minus_oracle": interval(center[-1], [draw[-1] for draw in draws]),
            "cells": cells,
        })
    return result


def evaluate(days):
    if not days or len({day.base_day_id for day, _ in days}) != len(days):
        raise ValueError("The grid requires at least one uniquely identified base day.")
    grid = _summarize([_rollouts(days, capacity) for capacity in CAPACITIES])
    return {
        "base_days": len(days),
        "high_risk_days": sum(high for _, high in days),
        "spike_days": sum(day.event.value != "normal" for day, _ in days),
        "bootstrap": "pointwise 95% paired percentile intervals, resampling whole base days",
        "alert_integration": "analytic expectation over alert draws conditional on latent risk",
        "capacities": [{"capacity_kwh": c, **result} for c, result in zip(CAPACITIES, grid, strict=True)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("reserve_value_manifest.json"))
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    days = base_days()
    frozen = manifest(days)
    if args.freeze_only:
        with args.manifest.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(frozen, file, indent=2, sort_keys=True)
            file.write("\n")
        return
    if frozen != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Reserve-value experiment does not match the frozen manifest.")
    args.out.mkdir(parents=True, exist_ok=True)
    _write_json(args.out / "reserve_value.json", {"manifest": frozen, **evaluate(days)})


if __name__ == "__main__":
    main()
