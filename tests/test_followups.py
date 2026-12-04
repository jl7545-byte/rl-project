import json
import unittest
from pathlib import Path

from src.day_bootstrap import paired_bootstrap
from src.scenarios import Event, SPLITS
from src.timing_sensitivity import TIMING_SPLIT, manifest, schedules


class FollowupTests(unittest.TestCase):
    def test_constant_pair_shift_has_degenerate_intervals(self):
        stats = paired_bootstrap([(2, 1), (12, 11), (20, 19)], resamples=100)
        for key in ("mean_delta", "p90_delta"):
            for value in (stats[key]["estimate"], *stats[key]["ci95"]):
                self.assertAlmostEqual(value, -1)

    def test_bootstrap_p90_is_difference_of_quantiles(self):
        pairs = [(3, 1), (2, 4)]
        stats = paired_bootstrap(pairs, resamples=100)
        self.assertAlmostEqual(stats["p90_delta"]["estimate"], 0.8)
        self.assertAlmostEqual(stats["mean_delta"]["estimate"], 0)
        self.assertEqual(stats, paired_bootstrap(pairs, resamples=100))

    def test_timing_pairs_change_only_shock_onset(self):
        self.assertNotIn(TIMING_SPLIT.seed, {split.seed for split in SPLITS})
        pairs = schedules()
        self.assertEqual(len({early.base_day_id for early, _, _ in pairs}), 500)
        self.assertEqual({delay for _, _, delay in pairs}, {False, True})
        for early, late, _ in pairs:
            self.assertEqual(early.base_day_id, late.base_day_id)
            self.assertEqual(early.hours[:18], late.hours[:18])
            self.assertEqual(early.hours[19], late.hours[19])
            self.assertEqual(early.hours[21:], late.hours[21:])
            if early.event is Event.NORMAL:
                self.assertEqual(early.hours, late.hours)
            else:
                self.assertNotEqual(early.hours[18], late.hours[18])
                self.assertNotEqual(early.hours[20], late.hours[20])
                self.assertAlmostEqual(sum(h.load_kwh for h in early.hours), sum(h.load_kwh for h in late.hours))
                self.assertAlmostEqual(sum(h.price_per_kwh for h in early.hours), sum(h.price_per_kwh for h in late.hours))
        path = Path(__file__).resolve().parents[1] / "timing_manifest.json"
        self.assertEqual(manifest(pairs), json.loads(path.read_text(encoding="utf-8")))
