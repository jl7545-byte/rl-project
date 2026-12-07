"""Exact operating-cost decomposition and breakeven verification (Proposition 1)."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .capacity_control import RESERVE, TARIFF
from .controllers import rollout
from .env import Alert
from .evaluate import _write_json
from .reserve_value import (
    BATTERY,
    CAPACITIES,
    NEGLIGIBLE,
    _with_alert,
    alert_levels,
    base_days,
    manifest,
)
from .scenarios import DEFAULT_CONFIG, Event, SPIKE_HOURS


BASE_PEAK_PRICE = 0.30


def _posterior_spike_prob(level: dict) -> float:
    p_h = DEFAULT_CONFIG.high_risk_probability
    s_hi = DEFAULT_CONFIG.event_probability_high
    s_lo = DEFAULT_CONFIG.event_probability_low
    joint = p_h * level["p_alert_high"] * s_hi + (1.0 - p_h) * level["p_alert_low"] * s_lo
    return joint / level["p_alert"]


def analyze_capacity(days, capacity_kwh: float, levels: list[dict]) -> dict:
    config = replace(BATTERY, capacity_kwh=capacity_kwh)
    eta_d = config.discharge_efficiency
    dp = DEFAULT_CONFIG.price_spike
    v = config.terminal_value_per_kwh
    w = config.wear_cost_per_kwh
    mu_base = eta_d * BASE_PEAK_PRICE - v - w

    max_identity_error = 0.0
    negative_unspent_days = 0
    by_event = {e: [] for e in Event}
    unspent_by_event = {e: [] for e in Event}
    spike_shift_by_event = {e: [] for e in Event}

    for day, _high in days:
        t_sum, t_hist = rollout(day.hours, TARIFF, config)
        r_sum, r_hist = rollout(_with_alert(day, Alert.ALERT).hours, RESERVE, config)
        actual = t_sum.operating_cost - r_sum.operating_cost

        d_spike = sum((-r_hist[h].action_kwh) - (-t_hist[h].action_kwh) for h in SPIKE_HOURS)
        d_unspent = r_sum.final_soc_kwh - t_sum.final_soc_kwh
        if d_unspent < -1e-9:
            negative_unspent_days += 1

        is_price = 1.0 if day.event in (Event.PRICE, Event.JOINT) else 0.0
        identity_val = eta_d * dp * is_price * d_spike - mu_base * d_unspent
        max_identity_error = max(max_identity_error, abs(actual - identity_val))

        by_event[day.event].append(actual)
        unspent_by_event[day.event].append(d_unspent)
        spike_shift_by_event[day.event].append(d_spike)

    # Conditional expectations under the generator's uniform 1/3 spike-type mix.
    spike_types = (Event.PRICE, Event.LOAD, Event.JOINT)
    g_s = mean(mean(by_event[e]) for e in spike_types)
    c_0 = -mean(by_event[Event.NORMAL])
    d_spike_price = mean(mean(spike_shift_by_event[e]) for e in (Event.PRICE, Event.JOINT))
    u_normal = mean(unspent_by_event[Event.NORMAL])
    u_spike = mean(mean(unspent_by_event[e]) for e in spike_types)

    denom = g_s + c_0
    p_alert_bar = levels[0]["p_alert"]
    p_star_zero = c_0 / denom if denom > 0 else None
    p_star_1c = (c_0 + NEGLIGIBLE / p_alert_bar) / denom if denom > 0 else None

    # Theoretical predictions for each alert level in the 30-cell grid.
    level_predictions = []
    for lv in levels:
        pa = lv["p_alert"]
        p_s_a = _posterior_spike_prob(lv)
        gap = lv["spike_risk_gap"]
        expected_savings = pa * (p_s_a * g_s - (1.0 - p_s_a) * c_0)
        voi = pa * (1.0 - pa) * gap * (g_s + c_0)
        d_savings_dv_dw = pa * (p_s_a * u_spike + (1.0 - p_s_a) * u_normal)
        d_voi_dv_dw = pa * (1.0 - pa) * gap * (u_spike - u_normal)
        level_predictions.append({
            "p_alert_high": lv["p_alert_high"],
            "p_alert_low": lv["p_alert_low"],
            "spike_risk_gap": gap,
            "posterior_spike_prob": p_s_a,
            "predicted_operating_savings": expected_savings,
            "predicted_voi_vs_random": voi,
            "d_savings_dv_or_dw": d_savings_dv_dw,
            "d_voi_dv_or_dw": d_voi_dv_dw,
        })

    return {
        "capacity_kwh": capacity_kwh,
        "max_identity_error": max_identity_error,
        "negative_unspent_days": negative_unspent_days,
        "mean_shifted_discharge_price_spikes_kwh": d_spike_price,
        "mean_unspent_normal_kwh": u_normal,
        "mean_unspent_spike_kwh": u_spike,
        "g_S_dollars_per_day": g_s,
        "c_0_dollars_per_day": c_0,
        "breakeven_posterior_p_star": p_star_zero,
        "one_cent_threshold_posterior_p_1c": p_star_1c,
        "levels": level_predictions,
    }


def evaluate(days, reserve_value_path: Path | None = None) -> dict:
    levels = alert_levels()
    p_h = DEFAULT_CONFIG.high_risk_probability
    p_s = p_h * DEFAULT_CONFIG.event_probability_high + (1.0 - p_h) * DEFAULT_CONFIG.event_probability_low
    eta_d = BATTERY.discharge_efficiency
    mu_base = eta_d * BASE_PEAK_PRICE - BATTERY.terminal_value_per_kwh - BATTERY.wear_cost_per_kwh

    capacities = [analyze_capacity(days, cap, levels) for cap in CAPACITIES]

    comparison = None
    if reserve_value_path is not None and reserve_value_path.exists():
        rv = json.loads(reserve_value_path.read_text(encoding="utf-8"))
        max_abs_diff = 0.0
        per_cell = []
        for cap_entry, rv_cap in zip(capacities, rv["capacities"], strict=True):
            for pred_lv, rv_cell in zip(cap_entry["levels"], rv_cap["cells"], strict=True):
                emp_s = rv_cell["operating_savings"]["estimate"]
                pred_s = pred_lv["predicted_operating_savings"]
                emp_voi = rv_cell["operating_gain_vs_random"]["estimate"]
                pred_voi = pred_lv["predicted_voi_vs_random"]
                max_abs_diff = max(max_abs_diff, abs(emp_s - pred_s))
                per_cell.append({
                    "capacity_kwh": cap_entry["capacity_kwh"],
                    "spike_risk_gap": pred_lv["spike_risk_gap"],
                    "predicted_savings_cents": pred_s * 100.0,
                    "empirical_savings_cents": emp_s * 100.0,
                    "diff_cents": (pred_s - emp_s) * 100.0,
                    "predicted_voi_cents": pred_voi * 100.0,
                    "empirical_voi_cents": emp_voi * 100.0,
                    "classification": rv_cell["classification"],
                })
        comparison = {
            "max_abs_savings_diff_cents": max_abs_diff * 100.0,
            "cells": per_cell,
        }

    return {
        "parameters": {
            "eta_d": eta_d,
            "base_peak_price": BASE_PEAK_PRICE,
            "price_spike_delta": DEFAULT_CONFIG.price_spike,
            "terminal_value_v": BATTERY.terminal_value_per_kwh,
            "wear_cost_w": BATTERY.wear_cost_per_kwh,
            "mu_base": mu_base,
            "eta_d_delta_p": eta_d * DEFAULT_CONFIG.price_spike,
            "unconditional_spike_prob_p_S": p_s,
            "marginal_alert_rate": levels[0]["p_alert"],
            "decision_tolerance_tau": NEGLIGIBLE,
        },
        "alert_levels": [
            {
                "p_alert_high": lv["p_alert_high"],
                "p_alert_low": lv["p_alert_low"],
                "p_alert": lv["p_alert"],
                "spike_risk_gap": lv["spike_risk_gap"],
                "posterior_spike_prob": _posterior_spike_prob(lv),
            }
            for lv in levels
        ],
        "capacities": capacities,
        "empirical_grid_comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("reserve_value_manifest.json"))
    args = parser.parse_args()

    days = base_days()
    frozen = manifest(days)
    if frozen != json.loads(args.manifest.read_text(encoding="utf-8")):
        parser.error("Reserve-value data does not match the frozen manifest.")

    rv_path = args.out / "reserve_value.json"
    result = evaluate(days, reserve_value_path=rv_path)
    args.out.mkdir(parents=True, exist_ok=True)
    _write_json(args.out / "reserve_theory.json", result)

    # Print concise summary table.
    print(f"Parameters: mu_base=${result['parameters']['mu_base']:.3f}/kWh, "
          f"eta_d*dp=${result['parameters']['eta_d_delta_p']:.3f}/kWh, "
          f"p_S={result['parameters']['unconditional_spike_prob_p_S']*100:.1f}%")
    print("\nAlert levels (p_alert = 38.0%):")
    for lv in result["alert_levels"]:
        print(f"  ({lv['p_alert_high']:.2f}/{lv['p_alert_low']:.2f})  "
              f"gap={lv['spike_risk_gap']*100:5.2f} pp  Pr(S|A)={lv['posterior_spike_prob']*100:5.2f}%")

    print("\nCapacity decomposition (1,500 frozen base days):")
    print(f"{'Cap':>4} {'MaxErr':>8} {'NegU':>4} {'d_sp|P':>7} {'u_0':>6} {'u_S':>6} "
          f"{'g_S($)':>8} {'c_0($)':>8} {'p*(%)':>7} {'p_1c(%)':>8}")
    for c in result["capacities"]:
        p0 = f"{c['breakeven_posterior_p_star']*100:6.1f}%" if c["breakeven_posterior_p_star"] is not None else "    n/a"
        p1 = f"{c['one_cent_threshold_posterior_p_1c']*100:7.1f}%" if c["one_cent_threshold_posterior_p_1c"] is not None else "     n/a"
        print(f"{c['capacity_kwh']:4.1f} {c['max_identity_error']:8.1e} {c['negative_unspent_days']:4d} "
              f"{c['mean_shifted_discharge_price_spikes_kwh']:7.3f} {c['mean_unspent_normal_kwh']:6.3f} "
              f"{c['mean_unspent_spike_kwh']:6.3f} {c['g_S_dollars_per_day']:+8.4f} "
              f"{c['c_0_dollars_per_day']:+8.4f} {p0:>7} {p1:>8}")

    if result["empirical_grid_comparison"] is not None:
        comp = result["empirical_grid_comparison"]
        print(f"\nMax |Prop1 - Empirical| across all 30 cells: {comp['max_abs_savings_diff_cents']:.3f} cents/day")
        for cap in CAPACITIES:
            rows = [r for r in comp["cells"] if r["capacity_kwh"] == cap]
            p_str = " ".join(f"{r['predicted_savings_cents']:+5.2f}" for r in rows)
            e_str = " ".join(f"{r['empirical_savings_cents']:+5.2f}" for r in rows)
            print(f"  C={cap:3.1f}  Prop1: [{p_str}]  Emp: [{e_str}]")


if __name__ == "__main__":
    main()
