import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from baselines.equal_weight import EqualWeightConfig, simulate_equal_weight
from ensemble.reference_audit import independent_values, verify_references


class ReferenceAudit(unittest.TestCase):
    def test_first_day_suspension_and_last_day_only_asset(self):
        frame = pd.DataFrame([
            ("01", "A", 10, False), ("01", "B", 12, False),
            ("02", "A", 20, True), ("02", "B", 13, False),
            ("03", "A", 21, True), ("03", "B", 14, True),
        ], columns=["date", "tic", "close", "tradable"])
        cfg = EqualWeightConfig(initial_amount=100)
        values = independent_values(frame, cfg)
        self.assertEqual(values.iloc[:2].tolist(), [100, 100])
        self.assertAlmostEqual(values.iloc[-1], 101.96)
        self.assertAlmostEqual(simulate_equal_weight(frame, cfg)["account_value"].account_value.iloc[-1],
                               values.iloc[-1])

    def test_original_validation_reference_ledgers(self):
        p4 = ROOT / "final_deliverables/P4"
        data = p4 / "02_training_data/dataset_splits"
        evidence, curves = verify_references(ROOT, "validation", data / "val_data.csv",
                                             data / "val_index.csv", p4 / "03_backtest_data/equal_weight_baseline")
        self.assertEqual(len(curves), 485)
        self.assertEqual(evidence["macd_equal_one_rows"], 0)
        self.assertAlmostEqual(evidence["metrics"]["equal_weight"]["sharpe"], 0.16176366170418155)
