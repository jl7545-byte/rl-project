import json
import unittest
from pathlib import Path

from src.controllers import TariffRule, idle_policy, rollout
from src.deployment import (
    DEPLOYMENT_SPLIT, PRICE_EVENTS, PriceSupportFallback, deployment_days, deployment_manifest,
    training_price_bins,
)
from src.env import HourInput, Observation
from src.scenarios import SPIKE_HOURS, SPLITS


class DeploymentTests(unittest.TestCase):
    def test_selects_current_price_only_and_passes_through_action_mask(self):
        support = frozenset({0, 1, 2, 3})
        policy = PriceSupportFallback(idle_policy, TariffRule(), support)
        together = (-1.0, 0.0)
        self.assertEqual(policy(Observation(18, 2, HourInput(0.60, 2)), together), 0)
        self.assertEqual(policy(Observation(18, 2, HourInput(0.75, 2)), together), -1)
        self.assertEqual(policy(Observation(18, 0, HourInput(0.75, 2)), (0.0,)), 0)
        self.assertEqual(policy(Observation(19, 2, HourInput(0.60, 2)), together), 0)

    def test_noop_on_supported_day_and_dispatches_at_unseen_price(self):
        rule = TariffRule()
        fallback = PriceSupportFallback(idle_policy, rule, training_price_bins())
        day = (HourInput(0.30, 2),) * 24
        self.assertEqual(rollout(day, fallback), rollout(day, idle_policy))
        shock = day[:18] + (HourInput(0.75, 2),) + day[19:]
        base, old = rollout(shock, idle_policy)
        updated, new = rollout(shock, fallback)
        self.assertEqual(old[:18], new[:18])
        self.assertEqual(new[18].action_kwh, -2)
        self.assertLess(updated.adjusted_bill, base.adjusted_bill)
        self.assertEqual(new[19].action_kwh, 0)

    def test_new_frozen_days_are_paired_and_change_price_only(self):
        self.assertNotIn(DEPLOYMENT_SPLIT.seed, {s.seed for s in SPLITS})
        self.assertNotIn(DEPLOYMENT_SPLIT.name, {s.name for s in SPLITS})
        rows = deployment_days()
        self.assertEqual(len({d.day_id for d in rows}), 1000)
        changed_days = 0
        for standard, stress in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(standard.base_day_id, stress.base_day_id)
            self.assertEqual(standard.event, stress.event)
            different = [i for i, (a, b) in enumerate(zip(standard.hours, stress.hours, strict=True)) if a != b]
            self.assertEqual(different, list(SPIKE_HOURS) if standard.event in PRICE_EVENTS else [])
            for i in different:
                self.assertEqual(stress.hours[i], HourInput(0.75, standard.hours[i].load_kwh, standard.hours[i].alert))
            changed_days += bool(different)
        self.assertGreater(changed_days, 0)
        path = Path(__file__).resolve().parents[1] / "deployment_manifest.json"
        self.assertEqual(deployment_manifest(rows, training_price_bins()), json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
