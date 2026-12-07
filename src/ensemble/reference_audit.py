"""Reconstruct the two common references and verify their provenance."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.data import sha256
from backtest.metrics import curve_metrics
from baselines.equal_weight import EqualWeightConfig, simulate_equal_weight
from ensemble.audit_runs import verify_hash
from ensemble.reconciliation import load_audit_market
from ensemble.selection import read_json, require_fields


def check_metrics(actual, expected):
    for key, value in expected.items():
        if isinstance(value, (list, str)) or value is None:
            require_fields(actual, {key: value}, "reference metrics")
        elif isinstance(actual[key], bool) or not np.isclose(actual[key], value, rtol=1e-10, atol=1e-9):
            raise ValueError(f"Reference metric mismatch: {key}")


def check_frame(path, expected):
    actual = pd.read_csv(path, float_precision="round_trip")
    pd.testing.assert_frame_equal(actual[list(expected)], expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-9)


def independent_values(market, cfg):
    """Each asset receives one reserved budget at its first executable close.

    Shift holdings and cash changes by one row because snapshots precede orders.
    A first tradable quote on the final date never leads to a purchase.
    """
    prices = market.pivot(index="date", columns="tic", values="close").sort_index()
    available = market.pivot(index="date", columns="tic", values="tradable").reindex_like(prices)
    if prices.isna().any().any() or available.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("Incomplete reference price or tradability panel")
    first = available & (available.cumsum() == 1)
    first.iloc[-1] = False
    budget = cfg.initial_amount / prices.shape[1]
    units = np.floor((budget + 1e-12) / (prices * (1 + cfg.buy_cost_pct))).where(first, 0)
    positions = units.cumsum().shift(fill_value=0)
    outlay = (units * prices).sum(axis=1) * (1 + cfg.buy_cost_pct)
    cash = cfg.initial_amount - outlay.cumsum().shift(fill_value=0)
    return cash + (positions * prices).sum(axis=1)


def verify_references(root, split, market_path, index_path, folder):
    universe = read_json((root / "config/sse48_baostock_v2_universe.json").read_bytes())
    spec = universe["splits"][split]
    tickers = universe["ordered_tickers"]
    hashes = {key: universe["csv_sha256"][spec[field]] for key, field in
              (("data", "data_file"), ("market_index", "index_file"))}
    verify_hash(market_path, hashes["data"])
    verify_hash(index_path, hashes["market_index"])
    manifest_path = folder / "run_manifest.json"
    manifest = read_json(manifest_path.read_bytes())
    cfg = EqualWeightConfig()
    config = asdict(cfg)
    config["tech_indicator_list"] = list(cfg.tech_indicator_list)
    require_fields(manifest, dict(status="completed", strategy="equal_weight_buy_and_hold",
                                  split=split, ordered_tickers=tickers, config=config,
                                  dates=dict(start=spec["start"], end=spec["end"],
                                             observations=spec["sessions"])), "reference run")
    require_fields(manifest["input_sha256"], hashes, "reference inputs")
    for name in ("account_value.csv", "holdings.csv", "trades.csv", "metrics.json", "normalized_curves.csv"):
        verify_hash(folder / name, manifest["output_sha256"][name])

    market = load_audit_market(market_path).sort_values(["date", "tic"])
    values = independent_values(market, cfg)
    dates = values.index.tolist()
    if (len(dates), dates[0], dates[-1]) != (spec["sessions"], spec["start"], spec["end"]):
        raise ValueError("Reference calendar mismatch")
    index = pd.read_csv(index_path, index_col="date", float_precision="round_trip")
    if index.index.tolist() != dates or not index.code.eq("sh.000016").all():
        raise ValueError("Expected the aligned SSE 50 price index")
    replay = simulate_equal_weight(market, cfg, expected_tickers=tickers)
    for key in ("account_value", "holdings", "trades"):
        check_frame(folder / (key + ".csv"), replay[key])
    np.testing.assert_allclose(replay["account_value"].account_value, values, rtol=1e-10)
    index_nav = index.close / index.close.iloc[0]
    curves = pd.DataFrame(dict(date=dates, equal_weight=values.to_numpy()/cfg.initial_amount,
                               market_index=index_nav.to_numpy()))
    check_frame(folder / "normalized_curves.csv", curves)
    metrics = dict(equal_weight=replay["metrics"], market_index=curve_metrics(index_nav * cfg.initial_amount))
    reported = read_json((folder / "metrics.json").read_bytes())
    for key, fields in metrics.items():
        check_metrics(reported[key], fields)
    evidence = dict(split=split, inputs=hashes, manifest_sha256=sha256(manifest_path),
                    account_sha256=manifest["output_sha256"]["account_value.csv"], metrics=metrics,
                    sessions=len(dates),
                    macd_equal_one_rows=int(market.macd.eq(1).sum()) if "macd" in market else None,
                    scope="Reference ledgers, normalized curves and full-period metrics")
    return evidence, curves


def check_strategy_references(report, curves, folder, index_path):
    """Only compare references actually supplied. Record independent joins separately."""
    coverage = {"market_index": 0, "equal_weight": 0}
    for row in report["runs"]:
        other = set(row["references"]) - {"market_index", "baseline_equal_weight"}
        if other:
            raise ValueError(f"Review unexpected reference names before handoff: {sorted(other)}")
        path = Path(row["account_path"])
        accounts = pd.read_csv(path)
        if accounts.date.tolist() != curves.date.tolist():
            raise ValueError(f"Strategy calendar differs from references: {path}")
        reported = read_json((path.parent / "metrics.json").read_bytes())
        expected = curves[["date"]].copy()
        expected["strategy"] = accounts.nav
        for name, key, source in (("market_index", "market_index", index_path),
                                  ("equal_weight", "baseline_equal_weight", folder / "account_value.csv")):
            if key not in row["references"]:
                if name in reported:
                    raise ValueError(f"Untraceable reference {name}: {path}")
                continue
            verify_hash(source, row["references"][key])
            check_metrics(reported[name], curve_metrics(curves[name] * 1_000_000))
            expected[name] = curves[name]
            coverage[name] += 1
        normalized = path.parent / "normalized_curves.csv"
        if normalized.exists():
            check_frame(normalized, expected)
    return coverage
