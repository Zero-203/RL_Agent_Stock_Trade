import csv
import io
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import select_ensemble
from ensemble.selection import choose, evaluate


def candidates():
    return [
        {"algorithm": algorithm, "seed": seed, "sharpe": -1.0}
        for algorithm in ("ppo", "recurrentppo", "sac", "tqc")
        for seed in (42, 2024, 2026)
    ]


class SelectionTests(unittest.TestCase):
    def test_negative_scores_select_best_individual_model(self):
        rows = candidates()
        rows[-1]["sharpe"] = -0.2
        rows[-2]["sharpe"] = -10.0
        self.assertEqual(choose(rows), rows[-1])

    def test_exact_tie_uses_algorithm_then_seed_regardless_of_input_order(self):
        rows = candidates()
        rows[0]["sharpe"] = -2.0
        expected = rows[1]
        self.assertEqual(choose(list(reversed(rows))), expected)

    def test_tolerance_is_inclusive_and_relative_to_the_maximum_only(self):
        rows = candidates()
        rows[0]["sharpe"] = -1.5e-9
        rows[1]["sharpe"] = -1e-9
        rows[-1]["sharpe"] = 0.0
        self.assertEqual(choose(rows), rows[1])

    def test_close_scores_outside_tolerance_use_unrounded_values(self):
        rows = candidates()
        rows[-1]["sharpe"] += 2e-9
        self.assertEqual(choose(rows), rows[-1])

    def test_every_expected_algorithm_seed_pair_is_required_exactly_once(self):
        rows = candidates()
        for case, invalid in {
            "missing": rows[:-1],
            "duplicate replacing a missing pair": rows[:-1] + [rows[0]],
            "extra duplicate": rows + [rows[0]],
            "unexpected algorithm": rows[:-1] + [dict(rows[-1], algorithm="a2c")],
            "unexpected seed": rows[:-1] + [dict(rows[-1], seed=1)],
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                choose(invalid)

    def test_one_invalid_score_blocks_selection(self):
        for score in (None, math.nan, math.inf, -math.inf):
            rows = candidates()
            rows[-1]["sharpe"] = score
            with self.subTest(score=score), self.assertRaises(ValueError):
                choose(rows)


class ArchiveIntegrationTests(unittest.TestCase):
    def test_changed_model_curve_or_split_blocks_selection(self):
        from ensemble.selection import read_candidate

        for change in ("model", "curve", "split"):
            def altered(*args):
                model, path, folder, files = read_candidate(*args)
                if change == "model":
                    model += b"changed"
                elif change == "curve":
                    files["account_value.csv"] += b"changed"
                else:
                    manifest = json.loads(files["run_manifest.json"])
                    manifest["split"] = "test"
                    files["run_manifest.json"] = json.dumps(manifest).encode()
                return model, path, folder, files

            with self.subTest(change=change), patch("ensemble.selection.read_candidate", altered):
                with self.assertRaises(ValueError):
                    evaluate(ROOT)

    def test_verified_candidates_match_both_teams_archived_results(self):
        archive_path = ROOT / "final_deliverables/P3/P3_validation_handoff.zip"
        with zipfile.ZipFile(archive_path) as archive:
            table = archive.read("P5_validation_candidates.csv").decode("utf-8-sig")
        expected = {
            (row["algorithm"], int(row["seed"])): row
            for row in csv.DictReader(io.StringIO(table))
        }
        result = evaluate(ROOT)
        verified = result["candidates"]
        self.assertEqual(len(verified), 12)
        self.assertEqual({(row["algorithm"], row["seed"]) for row in verified}, set(expected))
        self.assertEqual(len({row["model_sha256"] for row in verified}), 12)
        for row in verified:
            source = expected[row["algorithm"], row["seed"]]
            self.assertEqual(row["model_sha256"], source["model_sha256"])
            self.assertEqual(row["data_sha256"], source["data_sha256"])
            self.assertAlmostEqual(row["sharpe"], float(source["sharpe"]), delta=1e-12)

        # The published v1 handoff has a unique maximum across all twelve models.
        winner = max(expected.values(), key=lambda row: float(row["sharpe"]))
        self.assertEqual(result["selected"]["model_sha256"], winner["model_sha256"])


class OutputTests(unittest.TestCase):
    def test_preview_and_one_time_freeze(self):
        result = evaluate(ROOT)
        with tempfile.TemporaryDirectory() as temp, patch.object(select_ensemble, "evaluate", return_value=result):
            root = Path(temp)
            for name in ("src/ensemble/selection.py", "src/backtest/metrics.py"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes((ROOT / name).read_bytes())
            preview, record = select_ensemble.run(root)
            self.assertEqual(record["status"], "preview")
            self.assertNotIn("frozen_at_utc", record)
            self.assertFalse((root / "final_deliverables").exists())
            self.assertTrue((preview / "validation_candidates.csv").is_file())
            folder, record = select_ensemble.run(root, freeze=True)
            frozen = (folder / "selected_model.json").read_bytes()
            self.assertEqual(json.loads(frozen)["frozen_at_utc"], record["frozen_at_utc"])
            with self.assertRaises(ValueError):
                select_ensemble.run(root, freeze=True)
            self.assertEqual((folder / "selected_model.json").read_bytes(), frozen)

    def test_missing_input_records_failure_without_a_winner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                select_ensemble.run(root, freeze=True)
            path, = (root / "results/ensemble").glob("*/selection_record.json")
            record = json.loads(path.read_bytes())
            self.assertEqual(record["status"], "failed")
            self.assertIsNone(record["selected"])
            self.assertFalse((root / "final_deliverables").exists())


if __name__ == "__main__":
    unittest.main()
