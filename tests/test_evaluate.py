import unittest
from unittest.mock import patch

from src.evaluate import SETTINGS, _cohorts, _evaluate, paired_delta, quantile
from src.scenarios import Event, Variant, generate_split
from src.train import fit_ablation


class EvaluationTests(unittest.TestCase):
    def test_paired_delta_is_order_independent_and_rejects_bad_pairs(self):
        x = [
            {"day_id": "a", "adjusted_bill": 1.0, "operating_cost": 2.0},
            {"day_id": "b", "adjusted_bill": 4.0, "operating_cost": 5.0},
        ]
        y = [
            {"day_id": "b", "adjusted_bill": 2.0, "operating_cost": 3.0},
            {"day_id": "a", "adjusted_bill": 3.0, "operating_cost": 4.0},
        ]
        result = paired_delta(x, y)
        self.assertAlmostEqual(result["adjusted_bill_mean_delta"], 0)
        self.assertAlmostEqual(result["adjusted_bill_p90_delta"], 0.8)
        self.assertAlmostEqual(result["operating_cost_mean_delta"], 0)
        self.assertEqual(quantile([2.0], 0.9), 2.0)
        with self.assertRaises(ValueError):
            paired_delta(x, y[:1])
        with self.assertRaises(ValueError):
            paired_delta([x[0], x[0]], y)

    def test_stress_cohorts_and_full_policy_replay(self):
        pools = {split: generate_split(split)[:24] for split in ("train", "validation")}
        with patch("src.train.generate_split", side_effect=pools.__getitem__):
            artifact = fit_ablation(11, 1, oracle_validation=False, battery=SETTINGS["small_battery"])
        stress = generate_split("stress")
        base_ids = {
            next(day.base_day_id for day in stress if day.event is Event.NORMAL),
            next(day.base_day_id for day in stress if day.event is not Event.NORMAL),
        }
        days = generate_split("test")[:12] + tuple(day for day in stress if day.base_day_id in base_ids)
        collected = []

        class Collector:
            writerow = staticmethod(collected.append)

        with patch("src.evaluate.SEEDS", (11,)):
            cohorts, _ = _evaluate("small_battery", [artifact], days, Collector())
        self.assertEqual(len(collected), 8 * len(days))
        self.assertEqual(len({(r["day_id"], r["policy"]) for r in collected}), len(collected))
        self.assertEqual(cohorts["test/all"]["n_days"], 12)
        self.assertEqual(cohorts["stress_effect/noisy_alert/spike"]["n_days"], 1)
        self.assertEqual(cohorts["stress_effect/noisy_alert/spike"]["contrasts"]["tariff"]
                         ["adjusted_bill_mean_delta"]["mean"], 0)
        self.assertTrue(all(r["violations"] == 0 for r in collected))
        self.assertEqual(
            _cohorts(next(day for day in days if day.variant is Variant.STRONG_SPIKE and day.event is Event.NORMAL)),
            ["stress/strong_spike", "stress/strong_spike/normal"],
        )


if __name__ == "__main__":
    unittest.main()
