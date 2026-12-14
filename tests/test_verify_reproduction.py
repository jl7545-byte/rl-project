import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.verify_reproduction import _compare_dqn_json, _digest


class ReproductionVerifierTests(unittest.TestCase):
    def test_csv_check_ignores_checkout_line_endings_and_dqn_tolerance(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "results.csv"
            path.write_bytes(b"day,cost\n1,3.0\n")
            lf = _digest(path)
            path.write_bytes(b"day,cost\r\n1,3.0\r\n")
            self.assertEqual(lf, _digest(path))
            path.write_bytes(b"day,cost\r\n1,3.1\r\n")
            self.assertNotEqual(lf, _digest(path))

        ref = {
            "protocol": "continuous-double-dqn-v1",
            "cohorts": {
                "test/spike": {
                    "metrics": {
                        "dqn_reserve_on": {
                            "operating_cost_mean": {"mean": 5.3547, "sd": 0.0, "by_seed": [5.3547] * 5}
                        }
                    }
                }
            },
            "deployment_price_shock": {
                "dqn_reserve_on": {"triggered_hours_total": 840, "discharge_rate": 1.0}
            },
        }
        close = {
            "protocol": "continuous-double-dqn-v1",
            "cohorts": {
                "test/spike": {
                    "metrics": {
                        "dqn_reserve_on": {
                            "operating_cost_mean": {"mean": 5.3550, "sd": 0.001, "by_seed": [5.3550] * 5}
                        }
                    }
                }
            },
            "deployment_price_shock": {
                "dqn_reserve_on": {"triggered_hours_total": 840, "discharge_rate": 0.998}
            },
        }
        far = {
            "protocol": "continuous-double-dqn-v1",
            "cohorts": {
                "test/spike": {
                    "metrics": {
                        "dqn_reserve_on": {
                            "operating_cost_mean": {"mean": 5.4500, "sd": 0.0, "by_seed": [5.4500] * 5}
                        }
                    }
                }
            },
            "deployment_price_shock": {
                "dqn_reserve_on": {"triggered_hours_total": 840, "discharge_rate": 1.0}
            },
        }
        self.assertEqual(_compare_dqn_json(ref, close), [])
        self.assertTrue(len(_compare_dqn_json(ref, far)) > 0)
