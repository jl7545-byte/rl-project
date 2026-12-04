import unittest
from dataclasses import replace

from src.capacity_control import CAPACITIES, compare
from src.env import Alert, HourInput
from src.scenarios import Event, Scenario, Variant, VERSION


class CapacityControlTests(unittest.TestCase):
    def test_capacity_is_the_only_arm_difference(self):
        large, small = CAPACITIES.values()
        self.assertEqual(large.initial_soc_kwh, 3.0)
        self.assertEqual(small, replace(large, capacity_kwh=3.5))

    def test_hand_calculated_paired_bill_difference(self):
        hours = (HourInput(0.12, 0),) * 7 + (HourInput(0.20, 0),) * 9 + (
            HourInput(0.30, 1, Alert.ALERT),
            HourInput(0.30, 1, Alert.ALERT),
            HourInput(0.60, 3),
            HourInput(0.60, 3),
        ) + (HourInput(0.20, 0),) * 4
        day = Scenario("test-0000/standard", "test-0000", "test", 303, Variant.STANDARD, Event.JOINT, VERSION, hours)
        summary, rows = compare((day,))
        self.assertEqual({row["day_id"] for row in rows}, {day.day_id})
        spike = summary["test/spike"]
        large, small = spike["by_capacity"].values()
        # Reserve moves 2 kWh out of the early peak. The discrete action grid
        # delivers 1.5 kWh more later and leaves 0.5 kWh for terminal credit.
        difference = 2 * 0.95 * 0.30 - 1.5 * 0.95 * 0.60 - 0.5 * 0.20
        self.assertAlmostEqual(large["reserve_vs_tariff_mean"], 0)
        self.assertAlmostEqual(small["reserve_vs_tariff_mean"], difference)
        self.assertAlmostEqual(spike["small_minus_large_reserve_effect_mean"], difference)
        self.assertEqual(small["before_spike_extra_reserve_kwh_mean"], 2)
        with self.assertRaises(ValueError):
            compare((day, day))


if __name__ == "__main__":
    unittest.main()
