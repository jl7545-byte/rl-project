"""Unit tests for Proposition 1 verification, SARSA convergence, DQN, and capacity-only RL."""

import importlib.util
import unittest
from dataclasses import replace

from src.env import Alert, BatteryConfig, BatteryEnv, HourInput, Observation, feasible_actions
from src.reserve_theory import analyze_capacity
from src.reserve_value import alert_levels, base_days
from src.sarsa import ReserveReward, train as sarsa_train
from src.sarsa_convergence import _train_with_snapshots
from src.scenarios import SplitSpec, generate_scenarios, generate_split

HAS_TORCH = importlib.util.find_spec("torch") is not None


class ReserveTheoryTests(unittest.TestCase):
    def test_exact_single_day_identity_and_voi_linearity(self):
        days = base_days(SplitSpec("theory_test", 999, 60))
        levels = alert_levels()
        out = analyze_capacity(days, 3.5, levels)
        self.assertLess(out["max_identity_error"], 1e-12)
        self.assertEqual(out["negative_unspent_days"], 0)
        self.assertGreater(out["g_S_dollars_per_day"], 0.0)
        self.assertGreater(out["c_0_dollars_per_day"], 0.0)
        self.assertTrue(0.0 < out["breakeven_posterior_p_star"] < 0.20)
        # VoI must be strictly linear in the spike risk gap across alert levels.
        lv = out["levels"]
        self.assertAlmostEqual(lv[0]["predicted_voi_vs_random"], 0.0, places=12)
        ratio_1 = lv[1]["predicted_voi_vs_random"] / lv[1]["spike_risk_gap"]
        ratio_4 = lv[4]["predicted_voi_vs_random"] / lv[4]["spike_risk_gap"]
        self.assertAlmostEqual(ratio_1, ratio_4, places=12)


class SarsaConvergenceTests(unittest.TestCase):
    def test_snapshot_trainer_matches_original_sarsa_exactly(self):
        train_days = generate_split("train")[:40]
        val_days = generate_split("validation")[:20]
        battery = replace(BatteryConfig(), capacity_kwh=3.5, initial_soc_kwh=1.5)
        reward = ReserveReward(2.5, 0.04)

        orig_agent, orig_curve = sarsa_train(
            train_days, seed=11, epochs=3, alpha=0.16, trace_lambda=0.6, reserve=reward, config=battery,
        )
        snap_agent, snap_curve, snaps = _train_with_snapshots(
            train_days, val_days, None,
            seed=11, epochs=3, alpha=0.16, trace_lambda=0.6, reserve=reward, battery=battery,
            milestones=(1, 3),
        )
        self.assertEqual(orig_agent.q, snap_agent.q)
        self.assertEqual(len(snaps), 2)
        for p1, p2 in zip(orig_curve, snap_curve, strict=True):
            self.assertAlmostEqual(p1.mean_operating_cost, p2["mean_operating_cost"], places=12)
            self.assertGreaterEqual(p2["mean_squared_td_error"], 0.0)
            self.assertGreaterEqual(p2["mean_policy_entropy"], 0.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for Continuous Double DQN tests.")
class ContinuousDQNTests(unittest.TestCase):
    def test_continuous_encoding_linear_in_price_and_feasible_masking(self):
        from src.dqn import DQNPolicy, QNetwork, STATE_DIM, encode_continuous

        obs_60 = Observation(18, 3.0, HourInput(0.60, 2.0, Alert.NOT_APPLICABLE))
        obs_75 = Observation(18, 3.0, HourInput(0.75, 2.0, Alert.NOT_APPLICABLE))
        v60 = encode_continuous(obs_60, 3.5)
        v75 = encode_continuous(obs_75, 3.5)
        self.assertEqual(len(v60), STATE_DIM)
        self.assertAlmostEqual(v60[26], 2.0, places=6)
        self.assertAlmostEqual(v75[26], 2.5, places=6)
        self.assertEqual(v60[:26], v75[:26])

        # Policy must only ever output physically feasible actions even at boundary SoC.
        battery = replace(BatteryConfig(), capacity_kwh=3.5, initial_soc_kwh=0.0)
        pol = DQNPolicy(QNetwork(), battery.capacity_kwh)
        empty_obs = Observation(18, 0.0, HourInput(0.75, 0.4, Alert.NOT_APPLICABLE))
        allowed = feasible_actions(empty_obs, battery)
        chosen = pol(empty_obs, allowed)
        self.assertIn(chosen, allowed)

    def test_dqn_smoke_train_and_rollout(self):
        from src.dqn import train_dqn

        train_days = generate_split("train")[:40]
        val_days = generate_split("validation")[:20]
        battery = replace(BatteryConfig(), capacity_kwh=3.5, initial_soc_kwh=1.5)
        pol, curve, _ = train_dqn(
            train_days, val_days,
            seed=11, epochs=1, battery=battery, batch_size=16, rollout_batch=20, updates_per_rollout=2,
        )
        self.assertEqual(len(curve), 1)
        self.assertGreaterEqual(curve[0]["mean_huber_loss"], 0.0)
        self.assertGreaterEqual(curve[0]["mean_policy_entropy"], 0.0)
        env = BatteryEnv(battery)
        obs = env.reset(val_days[0].hours)
        while obs is not None:
            act = pol(obs, env.feasible_actions())
            obs = env.step(act).observation
        self.assertGreater(env.summary().operating_cost, 0.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for capacity-only RL control module.")
class CapacityControlRLTests(unittest.TestCase):
    def test_matched_initial_soc_invariants(self):
        from src.capacity_control_rl import MATCHED_LARGE, MATCHED_SMALL

        self.assertEqual(MATCHED_SMALL.initial_soc_kwh, MATCHED_LARGE.initial_soc_kwh)
        self.assertEqual(MATCHED_SMALL.initial_soc_kwh, 3.0)
        self.assertEqual(MATCHED_SMALL.capacity_kwh, 3.5)
        self.assertEqual(MATCHED_LARGE.capacity_kwh, 6.0)
