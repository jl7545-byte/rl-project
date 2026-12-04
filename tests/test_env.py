import unittest
from dataclasses import replace

from src.env import Alert, BatteryConfig, BatteryEnv, HourInput, dispatch_hour


def example_day(alert: Alert, spike: bool) -> list[HourInput]:
    loads = (
        0.5, 0.4, 0.4, 0.4, 0.5, 0.6, 0.8, 1.2, 1.1, 0.8, 0.7, 0.7,
        0.9, 0.8, 0.8, 0.9, 1.3, 1.6, 2.0, 1.8, 1.4, 1.1, 0.8, 0.6,
    )
    day = []
    for hour, load in enumerate(loads):
        price = 0.12 if hour < 7 else 0.30 if 16 <= hour < 21 else 0.20
        if spike and hour in (18, 19):
            price += 0.30
            load += 1.0
        day.append(HourInput(price, load, alert if hour in (16, 17) else Alert.NOT_APPLICABLE))
    return day


class BatteryEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.day = [HourInput(0.30, 2.0)] * 24
        self.env = BatteryEnv()

    def test_idle_reproduces_baseline_bill(self) -> None:
        self.env.reset(self.day)
        total_return = sum(self.env.step(0).reward for _ in self.day)
        summary = self.env.summary()
        self.assertAlmostEqual(summary.bill, 14.40)
        self.assertAlmostEqual(summary.adjusted_bill, summary.bill)
        self.assertAlmostEqual(total_return, -14.40)
        self.assertEqual(summary.wear_cost, 0)
        self.assertEqual(summary.throughput_kwh, 0)
        self.assertEqual(summary.peak_grid_import_kw, 2)

    def test_charge_discharge_energy_balance_and_cost(self) -> None:
        initial = self.env.reset(self.day)
        for action in (1, -1):
            with self.subTest(action=action):
                result = self.env.step(action)
                record = result.record
                self.assertEqual(record, dispatch_hour(record.observation, action, self.env.config))
                self.assertAlmostEqual(record.next_soc_kwh - record.observation.soc_kwh, action)
                self.assertAlmostEqual(
                    record.next_soc_kwh - record.observation.soc_kwh,
                    record.charge_from_grid_kwh * 0.95 - record.discharge_to_load_kwh / 0.95,
                )
                expected_import = 2 + 1 / 0.95 if action == 1 else 2 - 0.95
                self.assertAlmostEqual(record.grid_import_kwh, expected_import)
                self.assertAlmostEqual(record.bill, 0.30 * expected_import)
                self.assertAlmostEqual(record.throughput_kwh, 1)
                self.assertAlmostEqual(record.wear_cost, 0.02)
                self.assertAlmostEqual(result.reward, -0.30 * expected_import - 0.02)
        self.assertAlmostEqual(self.env.history[-1].next_soc_kwh, initial.soc_kwh)

    def test_capacity_ac_power_and_no_export_are_hard_constraints(self) -> None:
        config = BatteryConfig(max_charge_kw=1.0, max_discharge_kw=0.75)
        env = BatteryEnv(config)
        env.reset(self.day)
        self.assertEqual(env.feasible_actions(), (-0.5, 0.0, 0.5))
        for initial_soc, load, expected in (
            (0.0, 2.0, (0.0, 0.5, 1.0, 2.0)),
            (6.0, 2.0, (-2.0, -1.0, -0.5, 0.0)),
            (3.0, 0.0, (0.0, 0.5, 1.0, 2.0)),
            (3.0, 0.475, (-0.5, 0.0, 0.5, 1.0, 2.0)),
        ):
            with self.subTest(initial_soc=initial_soc, load=load):
                env = BatteryEnv(BatteryConfig(initial_soc_kwh=initial_soc))
                env.reset([HourInput(0.30, load)] * 24)
                self.assertEqual(env.feasible_actions(), expected)
                if load == 0.475:
                    self.assertAlmostEqual(env.step(-0.5).record.grid_import_kwh, 0.0)

    def test_rejected_action_does_not_mutate_episode(self) -> None:
        limited_day = [HourInput(0.30, 0.20)] * 24
        initial = self.env.reset(limited_day)
        for action in (-0.5, 0.25, float("nan")):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.env.step(action)
        self.assertEqual(self.env.history, ())
        self.assertEqual(self.env.step(0).record.observation, initial)

    def test_last_hour_adjustment_is_separate_from_bill_and_wear(self) -> None:
        for last_action, expected_adjustment in ((-1, 0.20), (1, -0.20)):
            with self.subTest(action=last_action):
                self.env.reset(self.day)
                earlier = [self.env.step(0) for _ in range(23)]
                self.assertTrue(all(not step.terminated and step.record.terminal_adjustment == 0 for step in earlier))
                final = self.env.step(last_action)
                self.assertTrue(final.terminated)
                self.assertIsNone(final.observation)
                summary = self.env.summary()
                self.assertAlmostEqual(summary.bill, 23 * 0.60 + final.record.bill)
                self.assertAlmostEqual(summary.terminal_adjustment, expected_adjustment)
                self.assertAlmostEqual(summary.adjusted_bill, summary.bill + expected_adjustment)
                self.assertAlmostEqual(summary.final_soc_kwh, 3.0 + last_action)
                self.assertAlmostEqual(summary.wear_cost, 0.02)
                self.assertAlmostEqual(sum(step.reward for step in earlier) + final.reward, -summary.operating_cost)

    def test_episode_boundaries_and_reset(self) -> None:
        with self.assertRaises(RuntimeError):
            self.env.step(0)
        initial = self.env.reset(iter(self.day))
        self.env.step(1)
        with self.assertRaises(RuntimeError):
            self.env.summary()
        with self.assertRaises(ValueError):
            self.env.reset(self.day[:-1])
        self.assertEqual(len(self.env.history), 1)
        for _ in range(23):
            self.env.step(0)
        with self.assertRaises(RuntimeError):
            self.env.step(0)
        with self.assertRaises(RuntimeError):
            self.env.feasible_actions()
        self.assertEqual(self.env.reset(self.day), initial)
        self.assertEqual(self.env.history, ())

    def test_three_example_days_do_not_expose_future_spike(self) -> None:
        episodes = (
            example_day(Alert.ALERT, spike=True),
            example_day(Alert.ALERT, spike=False),
            example_day(Alert.NO_ALERT, spike=True),
        )
        observations = []
        action_masks = []
        for day in episodes:
            obs = self.env.reset(day)
            trajectory = []
            masks = []
            while obs is not None:
                trajectory.append(obs)
                masks.append(self.env.feasible_actions())
                obs = self.env.step(0).observation
            observations.append(trajectory)
            action_masks.append(masks)
        a, b, c = observations
        self.assertEqual(a[:18], b[:18])
        self.assertEqual(action_masks[0][:18], action_masks[1][:18])
        self.assertEqual(a[:16], c[:16])
        self.assertEqual(a[18:], c[18:])
        self.assertEqual(a[20:], b[20:])
        for hour in (16, 17):
            self.assertEqual(a[hour].inputs.alert, Alert.ALERT)
            self.assertEqual(
                replace(c[hour].inputs, alert=Alert.ALERT),
                a[hour].inputs,
            )
        self.assertEqual(a[18].inputs, HourInput(0.60, 3.0))
        self.assertEqual(b[18].inputs, HourInput(0.30, 2.0))

    def test_invalid_inputs_and_configuration_are_rejected(self) -> None:
        for price, load in ((-0.1, 1.0), (0.20, float("inf")), (float("nan"), 1.0)):
            with self.subTest(price=price, load=load), self.assertRaises(ValueError):
                HourInput(price, load)
        for options in (
            {"initial_soc_kwh": 7.0},
            {"charge_efficiency": 0.0},
            {"discharge_efficiency": 1.1},
            {"max_charge_kw": -1},
            {"action_deltas_kwh": (-0.5, 0.5)},
            {"action_deltas_kwh": (0.0, 0.0)},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BatteryConfig(**options)


if __name__ == "__main__":
    unittest.main()
