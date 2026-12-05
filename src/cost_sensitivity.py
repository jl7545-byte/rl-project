"""Reprice fixed reserve-value trajectories under alternative cost assumptions."""

import argparse
import json
from dataclasses import replace
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import mean

from .evaluate import _write_json, quantile
from .reserve_value import (
    BOOTSTRAP_SEED, CAPACITIES, NEGLIGIBLE, RESAMPLES, alert_levels, base_days, classify, manifest, rule_pairs,
)
from .train import BATTERY


WEAR_RATES = (0.0, 0.02, 0.04)
TERMINAL_VALUES = (0.10, 0.20, 0.30)


def savings_components(tariff, reserve):
    """Coefficients of (1, w, v) for tariff minus reserve on the same day."""
    return (tariff.bill - reserve.bill, tariff.throughput_kwh - reserve.throughput_kwh,
            reserve.final_soc_kwh - tariff.final_soc_kwh)


def reprice(components, wear, terminal):
    bill, throughput, final_soc = components
    return bill + wear * throughput + terminal * final_soc


def _column_means(columns, resamples):
    n = len(columns[0])
    rng = Random(BOOTSTRAP_SEED)
    centers = tuple(mean(col) for col in columns)
    draws = []
    for _ in range(resamples):
        indexes = rng.choices(range(n), k=n)
        take = itemgetter(*indexes)
        draws.append(tuple(sum(take(col)) / n if n > 1 else col[0] for col in columns))
    return centers, draws


def _interval(estimate, draws):
    return {"estimate": estimate, "ci95": [quantile(draws, p) for p in (0.025, 0.975)]}


def _capacity(days, capacity, levels, resamples):
    config = replace(BATTERY, capacity_kwh=capacity)
    zero = (0.0, 0.0, 0.0)
    components = []
    for _, high, tariff, reserve in rule_pairs(days, config):
        effect = savings_components(tariff, reserve)
        components.append((*effect, *zero) if high else (*zero, *effect))
    # Resetting to the same seed for each capacity resamples the same ordered days.
    center, draws = _column_means(tuple(zip(*components, strict=True)), resamples)
    results = []
    for wear in WEAR_RATES:
        for terminal in TERMINAL_VALUES:
            centered_high = reprice(center[:3], wear, terminal)
            centered_low = reprice(center[3:], wear, terminal)
            draws_by_risk = [(reprice(row[:3], wear, terminal), reprice(row[3:], wear, terminal)) for row in draws]
            cells = []
            for level in levels:
                ph, pl = level["p_alert_high"], level["p_alert_low"]
                dh, dl = ph - levels[0]["p_alert_high"], pl - levels[0]["p_alert_low"]
                savings = _interval(
                    ph * centered_high + pl * centered_low, [ph * h + pl * l for h, l in draws_by_risk],
                )
                cells.append({
                    "operating_savings": savings,
                    "gain_vs_random": _interval(
                        dh * centered_high + dl * centered_low, [dh * h + dl * l for h, l in draws_by_risk],
                    ),
                    "classification": classify(savings["ci95"]),
                })
            results.append({"wear_cost_per_kwh": wear, "terminal_value_per_kwh": terminal, "cells": cells})
    return {"capacity_kwh": capacity, "assumptions": results}


def evaluate(days, *, resamples=RESAMPLES):
    if not days or len({day.base_day_id for day, _ in days}) != len(days) or resamples < 1:
        raise ValueError("Repricing requires distinct base days and positive bootstrap resamples.")
    levels = alert_levels()
    return {
        "base_days": len(days),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": resamples,
        "effect_band_dollars_per_day": NEGLIGIBLE,
        "alert_levels": levels,
        "capacities": [_capacity(days, capacity, levels, resamples) for capacity in CAPACITIES],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("reserve_value_manifest.json"))
    args = parser.parse_args()
    days = base_days()
    frozen = manifest(days)
    if frozen != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Reserve-value experiment does not match the frozen manifest.")
    args.out.mkdir(parents=True, exist_ok=True)
    _write_json(args.out / "cost_sensitivity.json", {"manifest": frozen, **evaluate(days)})


if __name__ == "__main__":
    main()
