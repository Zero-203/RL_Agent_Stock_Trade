"""Exercise the test intake using synthetic all-cash ledgers in a temporary directory."""
import copy
import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_p5_test import save_report
from backtest.data import sha256, write_json
from backtest.metrics import curve_metrics
from backtest.runner import threshold_identity, threshold_implementation_sha256, threshold_source_files
from ensemble.audit_runs import audit_deliveries, expected_runs, load_freeze, paired_differences


class TestIntake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freeze = load_freeze(ROOT)
        cls.expected = expected_runs(ROOT, cls.freeze)
        cls.universe = json.loads((ROOT / "config/sse48_baostock_v2_universe.json").read_bytes())
        cls.universe["ordered_tickers"] = ["AAA"]
        cls.universe["splits"]["test"].update(start="2023-01-03", end="2023-01-04", sessions=2)
        cls.environment = json.loads((ROOT / "config/train_model_p4_sac_tqc.json").read_bytes())["environment"]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def audit(self, *paths):
        return audit_deliveries(ROOT, paths, self.freeze, self.universe)

    def make_run(self, key, group="delivery"):
        algorithm, seed, mode = key
        expected = self.expected[key]
        folder = self.folder / group / f"{algorithm}_{seed}_{mode}"
        folder.mkdir(parents=True)
        cash = self.environment["initial_amount"]
        accepted = mode == "none"
        tables = {
            "account_value.csv": (
                "date,cash,holdings_value,account_value,cumulative_cost,gross_exposure,nav,daily_return,drawdown\n"
                f"2023-01-03,{cash},0,{cash},0,0,1,,0\n2023-01-04,{cash},0,{cash},0,0,1,0,0\n"
            ),
            "holdings.csv": (
                "date,tic,simulated_units,adjusted_mark_price,position_value\n"
                "2023-01-03,AAA,0,10,0\n2023-01-04,AAA,0,10,0\n"
            ),
            "actions.csv": (
                "date,valuation_date,tic,model_action,thresholded_action,threshold_mode,threshold_accepted,"
                "critic_policy_value,critic_zero_value,critic_delta,requested_shares,executed_shares,"
                "adjusted_execution_price,reason\n"
                f"2023-01-03,2023-01-04,AAA,0,0,{mode},{accepted},0,0,0,0,0,10,hold_or_integer_rounding\n"
            ),
            "trades.csv": (
                "sequence,side,environment_requested_shares,filled_shares,execution_price,cash_before,"
                "cash_after,position_before,position_after,fee,blocked_by_mask,date,tic,valuation_date\n"
            ),
        }
        for name, text in tables.items():
            (folder / name).write_text(text, encoding="utf-8")
        metrics = curve_metrics([cash, cash])
        metrics.update(cumulative_cost=0, trade_count=0, mean_gross_exposure=0, gross_turnover=0,
                       threshold_asset_rejection_rate=int(not accepted),
                       threshold_vector_rejection_rate=1 if mode == "critic" else None)
        write_json(folder / "metrics.json", {"strategy": metrics})
        source = {f"{p.parent.name}/{p.name}": sha256(p) for p in threshold_source_files()}
        identity = threshold_identity(mode, expected["threshold_config"], threshold_implementation_sha256())
        manifest = dict(
            algorithm=algorithm, seed=seed, status="completed", split="test", model_training_run_type="main",
            started_at_utc="2026-12-07T11:00:00+00:00", completed_at_utc="2026-12-07T11:01:00+00:00",
            ordered_tickers=["AAA"], deterministic=True, environment=self.environment,
            environment_code_sha256=self.freeze["selected"]["environment_code_sha256"],
            annualization=252, risk_free_rate=0, price_basis=self.environment["price_basis"],
            dates=dict(start="2023-01-03", end="2023-01-04", observations=2),
            checks=dict(all_dates_replayed=True, model_and_data_unchanged=True,
                        cash_fee_reward_reconciliation=True, masks_enforced_when_configured=True),
            input_sha256=dict(model=expected["model_sha256"], data=self.universe["csv_sha256"]["trade_data.csv"]),
            output_sha256={p.name: sha256(p) for p in folder.iterdir()},
            threshold_code_sha256=source,
            framework_code_sha256={p.name: sha256(p) for p in (ROOT / "src/backtest").glob("*.py")},
            **identity,
        )
        path = folder / "run_manifest.json"
        write_json(path, manifest)
        return path

    def test_empty_intake_lists_all_expected_runs(self):
        report = self.audit(self.folder)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["missing_count"], 24)
        self.assertIsNone(report["selected_test_account"])
        self.assertEqual([r["condition"] for r in report["runs"] if r["selected"]], ["P0"])
        save_report(report, self.folder / "empty")
        self.assertFalse((self.folder / "empty/paired_differences.csv").exists())

    def test_changed_frozen_candidate_export_is_rejected(self):
        folder = Path("final_deliverables/P5/selection_v1")
        shutil.copytree(ROOT / folder, self.folder / folder)
        table = self.folder / folder / "validation_candidates.csv"
        table.write_text(table.read_text().replace("ppo,2024,", "ppo,2025,"))
        with patch("ensemble.audit_runs.verify_hash"), patch("ensemble.audit_runs.evaluate",
                                                             return_value=self.freeze):
            with self.assertRaisesRegex(ValueError, "validation_candidates.csv"):
                load_freeze(self.folder)

    def test_complete_grid_reuses_winner_once_across_two_deliveries(self):
        for key in self.expected:
            self.make_run(key, "P3" if key[0] in ("ppo", "recurrentppo") else "P4")
        report = self.audit(self.folder / "P3", self.folder / "P4")
        self.assertEqual(report["status"], "complete", report["errors"])
        self.assertEqual(report["verified_count"], 24)
        self.assertIn("ppo_2024_none", report["selected_test_account"])
        self.assertTrue(all(row["sharpe"] is None for row in report["runs"]))
        self.assertEqual(report["market_verification"], "manifest_hash_only")
        self.assertEqual(report["reference_coverage"]["market_index"]["missing_or_unverified"], 24)
        save_report(report, self.folder / "complete")
        with (self.folder / "complete/paired_differences.csv").open(encoding="utf-8-sig") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 18)
        self.assertEqual({(p["algorithm"], int(p["seed"]), p["comparison"]) for p in pairs}, {
            (algorithm, seed, comparison)
            for algorithm in ("sac", "tqc")
            for seed in (42, 2024, 2026)
            for comparison in ("simple-none", "critic-none", "critic-simple")
        })
        for pair in pairs:
            self.assertEqual(pair["delta_sharpe"], "")
            self.assertEqual(pair["delta_threshold_vector_rejection_rate"], "")
            self.assertEqual(float(pair["delta_total_return"]), 0)
            expected = self.expected[pair["algorithm"], int(pair["seed"]), "none"]
            self.assertEqual(pair["model_sha256"], expected["model_sha256"])

        # Distinct values expose subtraction order and one-sided missing values.
        rows = {(r["algorithm"], r["seed"], r["threshold_mode"]): r for r in report["runs"]}
        rows["sac", 42, "simple"]["sharpe"] = 0.5
        rows["sac", 42, "simple"]["runtime"] = {"python": "3.12"}
        rows["sac", 42, "critic"]["runtime"] = {"python": "3.9"}
        rows["sac", 42, "critic"]["sharpe"] = -0.25
        rows["sac", 42, "simple"]["max_drawdown"] = -0.125
        pairs = {p["comparison"]: p for p in paired_differences(rows)
                 if p["algorithm"] == "sac" and p["seed"] == 42}
        self.assertIsNone(pairs["simple-none"]["delta_sharpe"])
        self.assertEqual(pairs["critic-simple"]["delta_sharpe"], -0.75)
        self.assertFalse(pairs["critic-simple"]["runtime_versions_match"])
        self.assertIsNone(pairs["simple-none"]["runtime_versions_match"])
        self.assertEqual(pairs["simple-none"]["delta_max_drawdown"], -0.125)
        self.assertEqual(pairs["critic-simple"]["delta_max_drawdown"], 0.125)

    def test_handoff_with_independent_references_and_tamper_rejection(self):
        from dataclasses import asdict
        import pandas as pd
        from baselines.equal_weight import EqualWeightConfig, simulate_equal_weight
        from prepare_p5_handoff import prepare

        market = self.folder / "trade_data.csv"
        index = self.folder / "test_index.csv"
        market.write_text("date,tic,close,tradable\n2023-01-03,AAA,10,1\n2023-01-04,AAA,10,1\n")
        index.write_text("date,code,close\n2023-01-03,sh.000016,100\n2023-01-04,sh.000016,101\n")
        self.universe = copy.deepcopy(self.universe)
        self.universe["csv_sha256"].update({p.name: sha256(p) for p in (market, index)})
        shutil.copytree(ROOT / "config", self.folder / "config")
        write_json(self.folder / "config/sse48_baostock_v2_universe.json", self.universe)
        shutil.copytree(ROOT / "final_deliverables/P5", self.folder / "final_deliverables/P5")
        for key in self.expected:
            self.make_run(key)
        base = self.folder / "reference"
        base.mkdir()
        sim = simulate_equal_weight(pd.read_csv(market))
        for name in ("account_value", "holdings", "trades"):
            sim[name].to_csv(base / (name + ".csv"), index=False)
        pd.DataFrame(dict(date=sim["dates"], equal_weight=sim["account_value"].nav,
                          market_index=[1, 1.01])).to_csv(base / "normalized_curves.csv", index=False)
        write_json(base / "metrics.json", dict(equal_weight=sim["metrics"],
                                               market_index=curve_metrics([1e6, 1.01e6])))
        manifest = dict(status="completed", strategy="equal_weight_buy_and_hold", split="test",
                        ordered_tickers=["AAA"], config=asdict(EqualWeightConfig()),
                        dates=dict(start="2023-01-03", end="2023-01-04", observations=2),
                        input_sha256=dict(data=sha256(market), market_index=sha256(index)),
                        output_sha256={p.name: sha256(p) for p in base.iterdir()})
        write_json(base / "run_manifest.json", manifest)
        args = self.folder, [self.folder / "delivery"], market, index, base, self.folder / "out"
        with patch("ensemble.audit_runs.load_freeze", return_value=self.freeze), patch(
                "ensemble.audit_runs.expected_runs", side_effect=lambda *_: copy.deepcopy(self.expected)):
            dest = prepare(*args)
            evidence = json.loads((dest / "handoff.json").read_bytes())
            self.assertEqual(evidence["formal_model"]["seed"], 2024)
            for name, digest in evidence["sha256"].items():
                self.assertEqual(sha256(dest / name), digest)
            self.assertEqual(len(pd.read_csv(dest / "strategies/paired_differences.csv")), 18)
            path = base / "normalized_curves.csv"
            path.write_text(path.read_text().replace("1.01", "1.25"))
            manifest["output_sha256"][path.name] = sha256(path)
            write_json(base / "run_manifest.json", manifest)
            with self.assertRaises(AssertionError):
                prepare(*args)
            self.assertEqual(list(args[-1].iterdir()), [dest])

    def test_market_is_checked_against_hash_and_execution_prices(self):
        self.universe = copy.deepcopy(self.universe)
        market = self.folder / "trade_data.csv"
        market.write_text("date,tic,close,tradable\n2023-01-03,AAA,10,1\n2023-01-04,AAA,10,1\n")
        self.universe["csv_sha256"]["trade_data.csv"] = sha256(market)
        path = self.make_run(("ppo", 2024, "none"))
        report = audit_deliveries(ROOT, [path], self.freeze, self.universe, market)
        self.assertEqual(report["verified_count"], 1, report["errors"])
        market.write_text(market.read_text().replace("AAA,10", "AAA,11"))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            audit_deliveries(ROOT, [path], self.freeze, self.universe, market)
        self.universe["csv_sha256"]["trade_data.csv"] = sha256(market)
        manifest = json.loads(path.read_bytes())
        manifest["input_sha256"]["data"] = sha256(market)
        write_json(path, manifest)
        report = audit_deliveries(ROOT, [path], self.freeze, self.universe, market)
        self.assertIn("market close", report["errors"][0])

    def test_duplicate_or_incomplete_winner_is_not_reused_twice(self):
        key = ("ppo", 2024, "none")
        path = self.make_run(key)
        partial = self.audit(path, path.parent)
        self.assertEqual(partial["verified_count"], 1)
        self.assertEqual(partial["missing_count"], 23)
        self.make_run(key, "repeat")
        report = self.audit(self.folder)
        self.assertEqual(report["status"], "failed")
        self.assertIsNone(report["selected_test_account"])
        self.assertIn("Duplicate", report["errors"][0])
        save_report(report, self.folder / "failed")
        self.assertFalse((self.folder / "failed/paired_differences.csv").exists())

    def test_invalid_identity_split_time_and_hashes_fail(self):
        path = self.make_run(("sac", 42, "critic"))
        valid = json.loads(path.read_bytes())
        for field, value in (
            ("split", "validation"), ("status", "failed"), ("seed", 3),
            ("started_at_utc", "2026-12-07T18:56:18+08:00"), ("started_at_utc", "2026-12-07T12:00:00"),
            ("threshold_config", {"delta_threshold": 1}), ("threshold_condition_sha256", "changed"),
            ("threshold_implementation_sha256", "changed"), ("threshold_code_sha256", {}),
            ("framework_code_sha256", {**valid["framework_code_sha256"], "metrics.py": "changed"}),
            ("input_sha256", {**valid["input_sha256"], "model": "other"}),
            ("input_sha256", {**valid["input_sha256"], "data": "other"}),
            ("input_sha256", {**valid["input_sha256"], "baseline_equal_weight": []}),
            ("output_sha256", {}), ("model_training_run_type", "pilot"),
        ):
            with self.subTest(field=field, value=value):
                write_json(path, {**valid, field: value})
                report = self.audit(self.folder)
                self.assertEqual(report["status"], "failed")
                self.assertEqual(report["verified_count"], 0)

    def test_metric_change_fails_with_or_without_updated_hash(self):
        path = self.make_run(("tqc", 2026, "simple"))
        metrics = path.parent / "metrics.json"
        values = json.loads(metrics.read_bytes())
        values["strategy"]["sharpe"] = 0
        write_json(metrics, values)
        self.assertIn("SHA256", self.audit(path)["errors"][0])
        manifest = json.loads(path.read_bytes())
        manifest["output_sha256"]["metrics.json"] = sha256(metrics)
        write_json(path, manifest)
        self.assertIn("sharpe", self.audit(path)["errors"][0])

    def test_empty_trade_log_still_requires_complete_header(self):
        path = self.make_run(("ppo", 42, "none"))
        trades = path.parent / "trades.csv"
        trades.write_text("date,tic,sequence,side\n")
        manifest = json.loads(path.read_bytes())
        manifest["output_sha256"]["trades.csv"] = sha256(trades)
        write_json(path, manifest)
        self.assertIn("Missing trade columns", self.audit(path)["errors"][0])


if __name__ == "__main__":
    unittest.main()
