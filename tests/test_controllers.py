import json
import unittest
from itertools import product
from unittest.mock import patch

from src.controllers import TariffRule, idle_policy, perfect_foresight, rollout
from src.env import Alert, BatteryConfig, BatteryEnv, HourInput, Observation
from src.sarsa import ReserveReward, Sarsa, train
from src.scenarios import generate_split
from src.train import fit_ablation, restore_policies


class ControllerTests(unittest.TestCase):
    def test_rule_uses_only_current_alert_and_feasible_actions(self):
        actions = (-2.0, -1.0, -0.5, 0.0, 0.5)
        rule = TariffRule(reserve_kwh=2.5)
        self.assertEqual(rule(Observation(16, 3, HourInput(0.30, 2, Alert.ALERT)), actions), -0.5)
        self.assertEqual(rule(Observation(16, 3, HourInput(0.30, 2, Alert.NO_ALERT)), actions), -2)
        self.assertEqual(rule(Observation(18, 3, HourInput(0.60, 2)), actions), -2)
        self.assertEqual(rule(Observation(5, 3, HourInput(0.12, 2)), actions), 0.5)
        self.assertEqual(rule(Observation(5, 6, HourInput(0.12, 2)), (0.0,)), 0)

    def test_oracle_matches_exhaustive_enumeration(self):
        day = (HourInput(0.30, 0),) * 21 + (
            HourInput(0.12, 0), HourInput(0.60, 1), HourInput(0.25, 1),
        )
        config = BatteryConfig(capacity_kwh=1, initial_soc_kwh=0, charge_efficiency=1,
                               discharge_efficiency=1, action_deltas_kwh=(-1, 0, 1))
        # Independently enumerate feasible binary SoC sequences, computing the bill by hand.
        costs = []
        for soc in product((0, 1), repeat=3):
            deltas = (soc[0], soc[1] - soc[0], soc[2] - soc[1])
            costs.append(sum((hour.load_kwh + delta) * hour.price_per_kwh
                             + abs(delta) * config.wear_cost_per_kwh
                             for hour, delta in zip(day[-3:], deltas)) - soc[-1] * 0.20)
        plan = perfect_foresight(day, config)
        self.assertAlmostEqual(plan.operating_cost, min(costs))
        self.assertEqual(plan.actions, (0,) * 21 + (1, -1, 0))
        summary, _ = rollout(day, lambda obs, _: plan.actions[obs.hour], config)
        self.assertAlmostEqual(summary.operating_cost, plan.operating_cost)

    def test_oracle_is_lower_bound_for_same_objective(self):
        for day in generate_split("validation")[:8]:
            plan = perfect_foresight(day.hours)
            for policy in (idle_policy, TariffRule(), TariffRule(reserve_kwh=2.5)):
                self.assertLessEqual(plan.operating_cost, rollout(day.hours, policy)[0].operating_cost + 1e-9)

    def test_lambda_zero_is_on_policy_one_step_sarsa(self):
        first = ((0, 0, 0, 0, 0), 0.0)
        selected = ((1, 0, 0, 0, 0), 0.5)
        greedy = (selected[0], 0.0)
        agent = Sarsa(0.5, 0)
        agent.q.update({selected: 2, greedy: 5})
        agent.update(first, 1, selected)
        self.assertEqual(agent.q[first], 1.5)
        agent.update(selected, 4, None)
        self.assertEqual(agent.q[selected], 3.0)
        self.assertEqual(agent.q[first], 1.5)

    def test_traces_assign_credit_and_do_not_cross_episodes(self):
        first = ((0, 0, 0, 0, 0), 0.0)
        second = ((1, 0, 0, 0, 0), 0.0)
        agent = Sarsa(0.5, 0.6)
        agent.update(first, 0, second)
        agent.update(second, 2, None)
        self.assertAlmostEqual(agent.q[first], 0.6)
        self.assertAlmostEqual(agent.q[second], 1.0)
        self.assertEqual(agent.traces, {})
        agent.update(first, 1, second)
        agent.start_episode()
        earlier = agent.q[first]
        agent.update(second, -1, None)
        self.assertEqual(agent.q[first], earlier)

    def test_reserve_penalty_not_in_accounting_or_after_warning(self):
        env = BatteryEnv()
        env.reset(HourInput(0.30, 2, Alert.ALERT) for _ in range(24))
        steps = [env.step(0) for _ in range(16)]
        steps.extend(env.step(a) for a in (-1, 0, 0))
        reward = ReserveReward(2.5, 0.10)
        self.assertEqual(reward.penalty(steps[15]), 0)
        self.assertAlmostEqual(reward.penalty(steps[16]), 0.05)
        self.assertAlmostEqual(reward.penalty(steps[17]), 0.05)
        self.assertEqual(reward.penalty(steps[18]), 0)
        for step in steps:
            self.assertAlmostEqual(step.reward, -step.record.operating_cost)

    def test_ablation_round_trip_and_split_isolation(self):
        pools = {split: generate_split(split)[:24] for split in ("train", "validation")}
        with patch("src.train.generate_split", side_effect=pools.__getitem__):
            artifact = fit_ablation(11, 2, oracle_validation=False)
            self.assertEqual(artifact, fit_ablation(11, 2, oracle_validation=False))
        groups = artifact["groups"]
        self.assertEqual(len(groups), 4)
        self.assertEqual({group["trace_lambda"] for group in groups.values()}, {0, 0.6})
        self.assertEqual(groups["lambda_zero_reserve_on"]["reserve"], groups["lambda_positive_reserve_on"]["reserve"])
        self.assertEqual(groups["lambda_zero_reserve_off"]["reserve"]["cost_per_kwh"], 0)
        self.assertTrue(all(len(group["curve"]) == 2 and group["q"] for group in groups.values()))
        battery, policies = restore_policies(json.loads(json.dumps(artifact)))
        self.assertEqual(len(policies), 7)
        for policy in policies.values():
            rollout(pools["validation"][0].hours, policy, battery)
        with self.assertRaises(ValueError):
            train(pools["validation"], seed=11, epochs=1, alpha=0.1, trace_lambda=0)


if __name__ == "__main__":
    unittest.main()
