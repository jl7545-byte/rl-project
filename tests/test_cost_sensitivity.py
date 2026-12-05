import unittest
from dataclasses import replace

from src.capacity_control import RESERVE, TARIFF
from src.controllers import rollout
from src.cost_sensitivity import TERMINAL_VALUES, WEAR_RATES, evaluate, reprice, savings_components
from src.env import Alert, EpisodeSummary
from src.reserve_value import _rollouts, _summarize, _with_alert, base_days
from src.scenarios import SplitSpec
from src.train import BATTERY


class CostSensitivityTests(unittest.TestCase):
    def test_savings_coefficients_use_reserve_minus_tariff_for_terminal_energy(self):
        tariff = EpisodeSummary(5, 0, 0, 4, 0, 0.5)
        reserve = EpisodeSummary(4, 0, 0, 3, 0, 1.5)
        self.assertEqual(savings_components(tariff, reserve), (1, 1, 1))
        self.assertAlmostEqual(reprice(savings_components(tariff, reserve), 0.04, 0.30), 1.34)

    def test_repricing_matches_alternate_environment_accounting_and_actions(self):
        nominal = replace(BATTERY, capacity_kwh=3.5)
        alternate = replace(nominal, wear_cost_per_kwh=0.04, terminal_value_per_kwh=0.10)
        for day, _ in base_days(SplitSpec("cost_sensitivity_unit", 777, 12)):
            alerted = _with_alert(day, Alert.ALERT)
            base = [rollout(day.hours, TARIFF, nominal), rollout(alerted.hours, RESERVE, nominal)]
            alt = [rollout(day.hours, TARIFF, alternate), rollout(alerted.hours, RESERVE, alternate)]
            for (_, before), (_, after) in zip(base, alt, strict=True):
                self.assertEqual([r.action_kwh for r in before], [r.action_kwh for r in after])
            self.assertAlmostEqual(
                reprice(savings_components(base[0][0], base[1][0]), 0.04, 0.10),
                alt[0][0].operating_cost - alt[1][0].operating_cost,
            )

    def test_nominal_repricing_matches_original_grid_mean_and_interval(self):
        days = base_days(SplitSpec("cost_sensitivity_unit", 777, 12))
        result = evaluate(days, resamples=60)["capacities"][0]["assumptions"]
        self.assertEqual(len(result), len(WEAR_RATES) * len(TERMINAL_VALUES))
        nominal = next(row["cells"] for row in result if row["wear_cost_per_kwh"] == BATTERY.wear_cost_per_kwh
                       and row["terminal_value_per_kwh"] == BATTERY.terminal_value_per_kwh)
        original = _summarize([_rollouts(days, 3.5)], resamples=60)[0]["cells"]
        for a, b in zip(nominal, original, strict=True):
            self.assertEqual(a["classification"], b["classification"])
            for new, old in (("operating_savings", "operating_savings"), ("gain_vs_random", "operating_gain_vs_random")):
                self.assertAlmostEqual(a[new]["estimate"], b[old]["estimate"], places=12)
                for lohi_a, lohi_b in zip(a[new]["ci95"], b[old]["ci95"], strict=True):
                    self.assertAlmostEqual(lohi_a, lohi_b, places=12)
