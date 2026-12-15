import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_p3_simple import CANDIDATES, PAIRS, select


def results(scores):
    return [
        {
            "algorithm": algorithm,
            "seed": seed,
            "model_sha256": f"{algorithm}:{seed}",
            "run_type": "main",
            "split": "validation",
            "threshold_mode": "simple",
            "threshold_config": json.dumps({"q_min": q}),
            "threshold_condition_id": str(q),
            "threshold_implementation_sha256": "code",
            "environment": "env",
            "environment_code_sha256": "env-code",
            "data_sha256": "val",
            "reference_sha256": "refs",
            "annualization": "252",
            "risk_free_rate": "0",
            "sharpe": str(scores[q]),
        }
        for q in CANDIDATES
        for algorithm, seed in sorted(PAIRS)
    ]


class SimpleSelectionTests(unittest.TestCase):
    def test_pilot_reviews_one_fold_and_keeps_empty_paths_visible(self):
        rows = [r for r in results({2: .1, 5: .2, 10: .3}) if r["seed"] == 42]
        for row in rows:
            ratio = {"2": .05, "5": .10, "10": .20}[row["threshold_condition_id"]]
            row.update(dataset_name="fold_1", run_type="pilot",
                       environment=json.dumps({"env_version": "v2_scale_invariant"}),
                       threshold_config=json.dumps({"rule": "notional_ratio_v1", "a_min": ratio}),
                       simple_rejection_rate=".5", mean_exposure=".9", active_trade_days="20.0",
                       first_trade_date="2022-01-04")
        rows[0].update(active_trade_days="0", first_trade_date="", mean_exposure="0", sharpe="")
        result = select(rows, fold="fold_1", pilot=True)
        self.assertEqual(result["selection_status"], "pending_review")
        self.assertEqual(result["nonempty_candidates_in_band"]["sac:42"], [.1, .2])
        self.assertEqual(result["nonempty_candidates_in_band"]["tqc:42"], [.05, .1, .2])
        self.assertIsNone(result["candidates"][0]["mean_sharpe"])
        self.assertFalse(result["candidates"][0]["diagnostics"]["sac:42"]["nonempty_in_band"])
        self.assertEqual(result["missing_or_invalid_controls"], ["sac:42", "tqc:42"])
        control = dict(rows[0], threshold_mode="none", threshold_config="{}", sharpe=".15")
        paired = select([*rows, control], fold="fold_1", pilot=True)
        self.assertAlmostEqual(paired["candidates"][1]["paired_sharpe_delta"]["sac:42"], .05)
        self.assertIsNone(paired["candidates"][0]["paired_sharpe_delta"]["sac:42"])
        self.assertEqual(paired["missing_or_invalid_controls"], ["tqc:42"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select([*rows, control, control], fold="fold_1", pilot=True)
        rows[-1]["dataset_name"] = "fold_2"
        with self.assertRaisesRegex(ValueError, "fold"):
            select(rows, fold="fold_1", pilot=True)

    def test_tied_means_choose_smaller_intervention(self):
        self.assertEqual(
            select(results({2: 0.25, 5: 0.25 + 5e-10, 10: 0.1}))["selected_q_min"], 2
        )

    def test_missing_and_nonfinite_values_disqualify_whole_candidate(self):
        rows = results({2: 0.25, 5: 0.2, 10: 0.1})
        rows.pop(0)
        next(r for r in rows if r["threshold_condition_id"] == "5")["sharpe"] = "nan"
        self.assertEqual(select(rows)["selected_q_min"], 10)
        rows[-1]["sharpe"] = ""
        self.assertEqual(select(rows)["selection_status"], "failed")

    def test_switching_model_or_using_test_is_rejected(self):
        rows = results({2: 0.25, 5: 0.2, 10: 0.1})
        rows[-1]["model_sha256"] = "another-model"
        with self.assertRaises(ValueError):
            select(rows)
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "validation"):
            select(rows)


if __name__ == "__main__":
    unittest.main()
