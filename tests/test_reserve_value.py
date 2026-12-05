import json
import unittest
from dataclasses import replace
from pathlib import Path

from src.capacity_control import RESERVE, TARIFF
from src.controllers import rollout
from src.env import Alert
from src.reserve_value import (
    ALERT_RATES, CAPACITIES, POOL, _rollouts, _summarize, _with_alert, alert_levels, base_days, classify, manifest,
)
from src.scenarios import ALERT_HOURS, DEFAULT_CONFIG, SPLITS, SplitSpec
from src.train import BATTERY


ROOT = Path(__file__).resolve().parents[1]


class ReserveValueTests(unittest.TestCase):
    def test_quality_varies_at_fixed_alert_rate(self):
        levels = alert_levels()
        for level in levels:
            self.assertAlmostEqual(level["p_alert"], 0.38)
        gaps = [level["spike_risk_gap"] for level in levels]
        self.assertEqual(gaps[0], 0)
        self.assertTrue(all(b > a for a, b in zip(gaps, gaps[1:])))
        self.assertIn((DEFAULT_CONFIG.alert_probability_high, DEFAULT_CONFIG.alert_probability_low), ALERT_RATES)

    def test_pool_and_rules_match_frozen_protocol(self):
        self.assertNotIn(POOL.seed, {*(split.seed for split in SPLITS), 505, 606})
        days = base_days()
        self.assertEqual(len({day.base_day_id for day, _ in days}), POOL.days)
        self.assertEqual(manifest(days), json.loads((ROOT / "reserve_value_manifest.json").read_text(encoding="utf-8")))

    def test_forced_alert_changes_only_alert_and_allocation_uses_latent_risk(self):
        days = base_days(SplitSpec("reserve_value_unit", 777, 12))
        for capacity in (CAPACITIES[0], CAPACITIES[-1]):
            battery = replace(BATTERY, capacity_kwh=capacity)
            columns = _rollouts(days, capacity)
            for (day, high), (cost_hi, cost_lo, bill_hi, bill_lo, gap) in zip(days, zip(*columns)):
                alerted = _with_alert(day, Alert.ALERT)
                self.assertEqual(tuple(i for i, (a, b) in enumerate(zip(day.hours, alerted.hours)) if a != b),
                                 ALERT_HOURS)
                self.assertEqual(tuple(replace(alerted.hours[t], alert=day.hours[t].alert) for t in ALERT_HOURS),
                                 tuple(day.hours[t] for t in ALERT_HOURS))
                tariff = rollout(day.hours, TARIFF, battery)
                self.assertEqual(tariff, rollout(day.hours, RESERVE, battery))
                reserve = rollout(alerted.hours, RESERVE, battery)[0]
                self.assertAlmostEqual(cost_hi + cost_lo, tariff[0].operating_cost - reserve.operating_cost)
                self.assertAlmostEqual(bill_hi + bill_lo, tariff[0].adjusted_bill - reserve.adjusted_bill)
                self.assertEqual((cost_lo, bill_lo) if high else (cost_hi, bill_hi), (0.0, 0.0))
                self.assertGreaterEqual(gap, 0)

    def test_bootstrap_quality_contrasts_and_decision_regions(self):
        # A constant high-risk forced-alert gain of $1/day gives exactly p_alert_high.
        columns = ((1.0, 1.0), (0, 0), (2, 2), (0, 0), (1.5, 1.5))
        result = _summarize([columns], resamples=30)[0]
        self.assertEqual(result["tariff_minus_oracle"]["ci95"], [1.5, 1.5])
        for cell, (ph, _) in zip(result["cells"], ALERT_RATES, strict=True):
            self.assertEqual(cell["operating_savings"]["ci95"], [ph, ph])
            self.assertEqual(cell["adjusted_bill_savings"]["estimate"], 2 * ph)
            self.assertEqual(cell["operating_gain_vs_random"]["ci95"], [ph - 0.38] * 2)
            self.assertEqual(cell["classification"], "worthwhile")
        # Identical days/capacities must produce identical paired intervals.
        variable = ((-1, 0, 2), (0, 1, 0), (0, 0, 0), (0, 1, 0), (1, 2, 3))
        a, b = _summarize([variable, variable], resamples=30)
        self.assertEqual(a, b)
        self.assertEqual(classify([-0.03, -0.02]), "harmful")
        self.assertEqual(classify([-0.01, 0.01]), "negligible")
        self.assertEqual(classify([0.0, 0.02]), "inconclusive")
