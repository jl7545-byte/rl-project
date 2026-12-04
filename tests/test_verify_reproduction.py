import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.verify_reproduction import _digest


class ReproductionVerifierTests(unittest.TestCase):
    def test_csv_check_ignores_checkout_line_endings_but_not_data(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "results.csv"
            path.write_bytes(b"day,cost\n1,3.0\n")
            lf = _digest(path)
            path.write_bytes(b"day,cost\r\n1,3.0\r\n")
            self.assertEqual(lf, _digest(path))
            path.write_bytes(b"day,cost\r\n1,3.1\r\n")
            self.assertNotEqual(lf, _digest(path))
