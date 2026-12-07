import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backtest.metrics import curve_metrics
from ensemble.reconciliation import load_audit_market, reconcile


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        dates = ["2021-01-04", "2021-01-05", "2021-01-06"]
        self.manifest = dict(
            dates=dict(start=dates[0], end=dates[-1], observations=3),
            ordered_tickers=["AAA"], annualization=252, risk_free_rate=0,
            threshold_mode="simple", threshold_config={"q_min": 10},
            environment=dict(initial_amount=1000, buy_cost_pct=.01, sell_cost_pct=.02, hmax=100),
        )
        # Buy 10 at 10, sell 10 at 11. Fees are 1 and 2.2, and the position is flat at the end.
        values = pd.Series([1000, 1009, 1006.8])
        exposure = [0, 110 / 1009, 0]
        self.frames = {
            "account_value": pd.DataFrame(dict(
                date=dates, cash=[1000, 899, 1006.8], holdings_value=[0, 110, 0],
                account_value=values, cumulative_cost=[0, 1, 3.2], gross_exposure=exposure,
                nav=values / 1000, daily_return=values.pct_change(), drawdown=values / values.cummax() - 1,
            )),
            "holdings": pd.DataFrame(dict(
                date=dates, tic="AAA", simulated_units=[0, 10, 0],
                adjusted_mark_price=[10, 11, 12], position_value=[0, 110, 0],
            )),
            "actions": pd.DataFrame(dict(
                date=dates[:-1], valuation_date=dates[1:], tic="AAA", model_action=[.1, -.1],
                thresholded_action=[.1, -.1], threshold_mode="simple", threshold_accepted=True,
                requested_shares=[10, -10], executed_shares=[10, -10],
                adjusted_execution_price=[10, 11], reason="filled",
            )),
            "trades": pd.DataFrame(dict(
                date=dates[:-1], valuation_date=dates[1:], tic="AAA", side=["buy", "sell"],
                sequence=0, environment_requested_shares=[10, -10], filled_shares=10,
                execution_price=[10, 11], cash_before=[1000, 899], cash_after=[899, 1006.8],
                position_before=[0, 10], position_after=[10, 0], fee=[1, 2.2], blocked_by_mask=False,
            )),
        }
        for name, frame in self.frames.items():
            frame.to_csv(self.folder / f"{name}.csv", index=False)
        self.metrics = curve_metrics(values)
        self.metrics.update(cumulative_cost=3.2, trade_count=2, mean_gross_exposure=sum(exposure)/3,
                            gross_turnover=.21, threshold_asset_rejection_rate=0,
                            threshold_vector_rejection_rate=None)
        (self.folder / "metrics.json").write_text(json.dumps({"strategy": self.metrics}))

    def test_round_trip_with_asymmetric_fees_and_negative_threshold_boundary(self):
        self.assertEqual(reconcile(self.folder, self.manifest)["trade_count"], 2)

    def test_market_calendar_close_tradability_and_adjustment(self):
        quotes = self.frames["holdings"].rename(columns={"adjusted_mark_price": "close"})
        quotes["tradable"] = True
        quotes["raw_close"] = quotes["close"] / 2
        quotes["corporate_action_factor"] = 2
        path = self.folder / "market.csv"
        quotes.iloc[::-1].to_csv(path, index=False)
        market = load_audit_market(path)
        self.assertEqual(reconcile(self.folder, self.manifest, market)["trade_count"], 2)
        for column, value in [("date", "2021-01-07"), ("close", 99), ("tradable", False)]:
            with self.subTest(column=column):
                altered = market.copy()
                altered.loc[1, column] = value
                with self.assertRaises(ValueError):
                    reconcile(self.folder, self.manifest, altered)
        quotes["corporate_action_factor"] = 3
        quotes.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "adjusted close"):
            load_audit_market(path)

    def test_inconsistent_ledger_is_rejected(self):
        for name, column, value in [
            ("actions", "valuation_date", "2021-01-06"),
            ("actions", "threshold_accepted", False),
            ("actions", "executed_shares", 9),
            ("holdings", "tic", "BBB"),
            ("holdings", "position_value", 1),
            ("trades", "fee", 2),
            ("trades", "cash_after", 901),
            ("trades", "side", "sell"),
            ("trades", "sequence", 1),
            ("account_value", "cash", 999),
            ("account_value", "drawdown", -.1),
        ]:
            with self.subTest(file=name, column=column):
                path = self.folder / f"{name}.csv"
                changed = self.frames[name].copy()
                changed.loc[0, column] = value
                changed.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    reconcile(self.folder, self.manifest)
                self.frames[name].to_csv(path, index=False)

    def test_zero_fill_must_be_possible_at_its_priority_slot(self):
        # AAA consumes nearly all the opening cash. A larger BBB request cannot
        # have been skipped just because cash was exhausted at the end of the day.
        for name in ("holdings", "actions"):
            extra = self.frames[name].assign(tic="BBB")
            if name == "holdings":
                extra = extra.assign(simulated_units=0, adjusted_mark_price=950, position_value=0)
            else:
                extra = extra.assign(
                    model_action=[.2, 0], thresholded_action=[.2, 0], threshold_accepted=[True, False],
                    requested_shares=[20, 0], executed_shares=0, adjusted_execution_price=950,
                    reason=["cash_position_or_environment_limit", "hold_or_integer_rounding"],
                )
            pd.concat([self.frames[name], extra]).to_csv(self.folder / f"{name}.csv", index=False)
        self.manifest["ordered_tickers"].append("BBB")
        self.metrics["threshold_asset_rejection_rate"] = .25
        (self.folder / "metrics.json").write_text(json.dumps({"strategy": self.metrics}))
        holdings = pd.read_csv(self.folder / "holdings.csv")
        market = holdings.rename(columns={"adjusted_mark_price": "close"}).assign(tradable=True)
        self.frames["trades"].assign(sequence=[1, 0]).to_csv(self.folder / "trades.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Affordable"):
            reconcile(self.folder, self.manifest, market)
        # Tied requests permit either order, but only AAA first explains these fills.
        actions = pd.read_csv(self.folder / "actions.csv")
        actions.loc[2, ["model_action", "thresholded_action", "requested_shares"]] = [.1, .1, 10]
        actions.to_csv(self.folder / "actions.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Affordable"):
            reconcile(self.folder, self.manifest, market)
        self.frames["trades"].to_csv(self.folder / "trades.csv", index=False)
        self.assertEqual(reconcile(self.folder, self.manifest, market)["trade_count"], 2)

    def test_missing_trade_and_fabricated_metric_are_rejected(self):
        path = self.folder / "trades.csv"
        self.frames["trades"].iloc[:1].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Trade identities"):
            reconcile(self.folder, self.manifest)
        self.frames["trades"].to_csv(path, index=False)
        self.metrics["sharpe"] += 1
        (self.folder / "metrics.json").write_text(json.dumps({"strategy": self.metrics}))
        with self.assertRaisesRegex(ValueError, "sharpe"):
            reconcile(self.folder, self.manifest)

    def test_archived_critic_run_without_trades_has_null_sharpe(self):
        runs = ROOT / "final_deliverables/P4/03_backtest_data/formal_validation"
        for folder in runs.glob("sac_s42_validation_critic-*"):
            if json.loads((folder / "metrics.json").read_bytes())["strategy"]["trade_count"] == 0:
                metrics = reconcile(folder, json.loads((folder / "run_manifest.json").read_bytes()))
                self.assertIsNone(metrics["sharpe"])
                self.assertEqual(metrics["gross_turnover"], 0)
                return
        self.fail("Expected an archived zero-trade SAC validation run")
