"""Use synthetic test metrics to check locked identities, contrasts and missing values."""
import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_p5_stability_test as comparison
from backtest.data import sha256, write_json
from ensemble.audit_runs import expected_runs


class StabilityTestComparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        base = self.root / "final_deliverables/P5"
        record = base / "selection_v1/selection_record.json"
        record.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / record.relative_to(self.root), record)
        replay = base / "reproduction_v1/validation_audit.json"
        replay.parent.mkdir()
        shutil.copyfile(ROOT / replay.relative_to(self.root), replay)
        freeze = json.loads(record.read_bytes())
        self.path = base / "stability_v1/decision.json"
        self.path.parent.mkdir()
        robust = comparison.select_robust(freeze["candidates"])
        self.decision = dict(
            split="validation", formal_selection_changed=False,
            analysis_sha256=sha256(ROOT / "src/ensemble/stability.py"), replay_audit_sha256=sha256(replay),
            formal_model=comparison.identity(freeze["selected"]),
            robust_algorithm=robust["algorithm"], robust_model=robust,
            selection_record_sha256=sha256(record),
        )
        write_json(self.path, self.decision)
        runs = list(expected_runs(ROOT, freeze).values())
        for run in runs:
            score = {42: 3., 2024: 2., 2026: 1.}[run["seed"]] if run["threshold_mode"] == "none" else 99.
            run.update(sharpe=score, total_return=score/10, max_drawdown=-score/10,
                       manifest_sha256="synthetic", account_path="synthetic")
        self.report = dict(status="complete", verified_count=24, test_data_sha256="synthetic",
                           market_verification="prices_and_tradability_for_verified_runs", runs=runs)

    def test_uses_validation_representative_even_when_another_seed_wins_on_test(self):
        with patch.object(comparison, "audit", return_value=self.report) as audit:
            output = comparison.evaluate(self.root, ["inputs"], "market", self.root / "results")
        audit.assert_called_once_with(self.root, ["inputs"], "market")
        result = json.loads((output / "comparison.json").read_bytes())
        self.assertEqual(result["decision_sha256"], sha256(self.path))
        self.assertEqual(len(result["stability"]), 12)
        self.assertTrue((output / "stability.csv").is_file())
        self.assertEqual(result["stability"][0]["mean"], 2)
        with (output / "comparison.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 6)
        rows = {r["role"]: r for r in result["rows"]}
        self.assertEqual(rows["representative"]["seed"], 2026)
        self.assertEqual(rows["representative"]["delta_vs_formal_sharpe"], -1)
        self.assertEqual(rows["seed_mean"]["delta_vs_representative_sharpe"], 1)
        self.assertEqual(rows["seed_sample_sd"]["sharpe"], 1)
        self.assertIsNone(rows["seed_sample_sd"]["delta_vs_formal_sharpe"])

    def test_undefined_sharpe_only_invalidates_affected_statistics(self):
        for run in self.report["runs"]:
            if run["seed"] == 42:
                run["sharpe"] = None
        rows = comparison.compare(self.decision, self.report)
        self.assertIsNone(comparison.test_summaries(self.report["runs"])[0]["sd"])
        for summary in rows[-2:]:
            self.assertIsNone(summary["sharpe"])
            self.assertIsNone(summary["delta_vs_formal_sharpe"])
            self.assertIsNotNone(summary["total_return"])

    def test_reject_changed_representative_before_test_access(self):
        self.decision["robust_model"]["seed"] = 42
        write_json(self.path, self.decision)
        with patch.object(comparison, "audit") as audit:
            with self.assertRaisesRegex(ValueError, "validation representative"):
                comparison.evaluate(self.root, [], "market", self.root / "results")
            audit.assert_not_called()

    def test_reject_partial_unchecked_or_mismatched_delivery(self):
        for override in (dict(status="incomplete"), dict(verified_count=23),
                         dict(market_verification="manifest_hash_only")):
            with self.assertRaises(ValueError):
                comparison.compare(self.decision, {**self.report, **override})
        self.decision["robust_model"]["model_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "representative"):
            comparison.compare(self.decision, self.report)
