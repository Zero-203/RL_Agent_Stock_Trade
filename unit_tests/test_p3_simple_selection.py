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
