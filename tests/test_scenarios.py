import json
import unittest
from dataclasses import replace
from pathlib import Path

from src.env import Alert, BatteryEnv
from src.scenarios import DEFAULT_CONFIG, Event, Variant, build_manifest, generate_split


class ScenarioTests(unittest.TestCase):
    def test_splits_are_disjoint_and_repeatable(self):
        sizes = {"train": (1200, 101), "validation": (300, 202), "test": (500, 303), "stress": (200, 404)}
        seen_base = set()
        seen_days = set()
        for split, (count, seed) in sizes.items():
            days = generate_split(split)
            self.assertEqual(days, generate_split(split))
            self.assertEqual(len(days), count * (3 if split == "stress" else 1))
            base_ids = {day.base_day_id for day in days}
            self.assertEqual(len(base_ids), count)
            self.assertTrue(seen_base.isdisjoint(base_ids))
            self.assertEqual({day.split for day in days}, {split})
            self.assertEqual({day.split_seed for day in days}, {seed})
            for day in days:
                self.assertNotIn(day.day_id, seen_days)
                seen_days.add(day.day_id)
            seen_base.update(base_ids)
        with self.assertRaises(ValueError):
            generate_split("unknown")

    def test_hint_does_not_depend_on_realized_event(self):
        never = replace(DEFAULT_CONFIG, event_probability_high=0, event_probability_low=0)
        always = replace(DEFAULT_CONFIG, event_probability_high=1, event_probability_low=1)
        no_events = generate_split("test", never)
        all_events = generate_split("test", always)
        for a, b in zip(no_events, all_events):
            self.assertEqual(a.day_id, b.day_id)
            self.assertEqual(a.event, Event.NORMAL)
            self.assertNotEqual(b.event, Event.NORMAL)
            self.assertEqual(a.hours[:18], b.hours[:18])
            self.assertEqual(a.hours[20:], b.hours[20:])
            self.assertEqual([hour.alert for hour in a.hours], [hour.alert for hour in b.hours])
            for idx in (18, 19):
                price_delta = 0.30 if b.event in (Event.PRICE, Event.JOINT) else 0
                load_delta = 1.0 if b.event in (Event.LOAD, Event.JOINT) else 0
                self.assertAlmostEqual(b.hours[idx].price_per_kwh - a.hours[idx].price_per_kwh, price_delta)
                self.assertAlmostEqual(b.hours[idx].load_kwh - a.hours[idx].load_kwh, load_delta)

    def test_standard_hint_is_informative_but_imperfect(self):
        days = generate_split("test")
        self.assertEqual({day.event for day in days}, set(Event))
        rates = {}
        for alert in (Alert.ALERT, Alert.NO_ALERT):
            group = [day for day in days if day.hours[16].alert == alert]
            events = sum(day.event != Event.NORMAL for day in group)
            self.assertTrue(0 < events < len(group))
            rates[alert] = events / len(group)
        c = DEFAULT_CONFIG
        prior = (c.high_risk_probability, 1 - c.high_risk_probability)
        alert_prob = (c.alert_probability_high, c.alert_probability_low)
        event_prob = (c.event_probability_high, c.event_probability_low)
        for alert, expected in ((Alert.ALERT, 47.9), (Alert.NO_ALERT, 15.8)):
            likelihood = alert_prob if alert is Alert.ALERT else tuple(1 - p for p in alert_prob)
            weights = [p * q for p, q in zip(prior, likelihood, strict=True)]
            posterior = sum(w * p for w, p in zip(weights, event_prob, strict=True)) / sum(weights)
            self.assertEqual(round(100 * posterior, 1), expected)  # Values quoted in the report.
            self.assertAlmostEqual(rates[alert], posterior, delta=0.10)
        for day in days:
            self.assertEqual(len(day.hours), 24)
            self.assertEqual(day.hours[16].alert, day.hours[17].alert)
            for idx, hour in enumerate(day.hours):
                self.assertGreaterEqual(hour.load_kwh, 0.10)
                if idx not in (16, 17):
                    self.assertIs(hour.alert, Alert.NOT_APPLICABLE)

    def test_stress_variants_modify_only_one_factor(self):
        by_base = {}
        for day in generate_split("stress"):
            by_base.setdefault(day.base_day_id, {})[day.variant] = day
        changed_alerts = 0
        changed_spikes = 0
        for variants in by_base.values():
            self.assertEqual(set(variants), set(Variant))
            standard, strong, noisy = (variants[variant] for variant in Variant)
            self.assertEqual(standard.event, noisy.event)
            self.assertEqual(standard.event, strong.event)
            for i, (base, harder, less_reliable) in enumerate(zip(standard.hours, strong.hours, noisy.hours)):
                self.assertEqual(replace(less_reliable, alert=base.alert), base)
                self.assertEqual(harder.alert, base.alert)
                if i not in (16, 17):
                    self.assertEqual(less_reliable.alert, base.alert)
                else:
                    changed_alerts += less_reliable.alert != base.alert
                price_delta = 0.15 if i in (18, 19) and standard.event in (Event.PRICE, Event.JOINT) else 0
                load_delta = 0.50 if i in (18, 19) and standard.event in (Event.LOAD, Event.JOINT) else 0
                self.assertAlmostEqual(harder.price_per_kwh - base.price_per_kwh, price_delta)
                self.assertAlmostEqual(harder.load_kwh - base.load_kwh, load_delta)
                changed_spikes += harder != base
        self.assertGreater(changed_alerts, 0)
        self.assertGreater(changed_spikes, 0)

    def test_manifest_and_environment_integration(self):
        manifest_path = Path(__file__).resolve().parents[1] / "scenario_manifest.json"
        self.assertEqual(build_manifest(), json.loads(manifest_path.read_text(encoding="utf-8")))
        env = BatteryEnv()
        for split in ("train", "validation", "test", "stress"):
            for day in generate_split(split):
                obs = env.reset(day.hours)
                for hour, inputs in enumerate(day.hours):
                    self.assertEqual((obs.hour, obs.inputs), (hour, inputs))
                    step = env.step(0)
                    obs = step.observation
                self.assertIsNone(obs)
                self.assertAlmostEqual(env.summary().bill, sum(h.load_kwh * h.price_per_kwh for h in day.hours))


if __name__ == "__main__":
    unittest.main()
