"""Reconcile published validation evidence without changing the P5 freeze."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

from backtest.metrics import curve_metrics
from ensemble.reconciliation import reconcile
from ensemble.selection import PACKAGE, SEEDS, check_text_hash, read_json, require_fields


def verify_baseline(p4: Path):
    """Independently reconstruct this split's 48 initial purchases and daily marks."""
    data = p4 / "02_training_data/dataset_splits"
    folder = p4 / "03_backtest_data/equal_weight_baseline"
    run = read_json((folder / "run_manifest.json").read_bytes())
    require_fields(run, {"split": "validation", "status": "completed"}, "equal weight")
    for name, key in (("val_data.csv", "data"), ("val_index.csv", "market_index")):
        check_text_hash((data / name).read_bytes(), run["input_sha256"][key], name)
    for name, digest in run["output_sha256"].items():
        check_text_hash((folder / name).read_bytes(), digest, name)

    market = pd.read_csv(data / "val_data.csv", usecols=["date", "tic", "close", "tradable"])
    prices = market.pivot(index="date", columns="tic", values="close")[run["ordered_tickers"]]
    first = market[market.date == prices.index[0]]
    if prices.shape != (485, 48) or not first.tradable.all():
        raise ValueError("Expected the SSE48 validation panel with all assets tradable on day one")
    initial = 1_000_000
    units = np.floor((initial / 48) / (prices.iloc[0] * 1.001))
    values = units * prices.iloc[0]
    fees = values.sum() * 0.001
    cash = initial - values.sum() - fees
    trades = pd.read_csv(folder / "trades.csv").set_index("tic").loc[units.index]
    if len(trades) != 48 or not (trades.date == prices.index[0]).all():
        raise ValueError("Unexpected equal-weight purchases")
    np.testing.assert_array_equal(trades.filled_shares, units)
    np.testing.assert_allclose(trades.fee, values * 0.001, rtol=1e-12)
    holdings = pd.read_csv(folder / "holdings.csv").set_index(["date", "tic"]).sort_index()
    marks = prices * units
    marks.iloc[0] = 0
    pd.testing.assert_index_equal(holdings.index, marks.stack().index)
    np.testing.assert_allclose(holdings.position_value, marks.stack(), rtol=1e-12)
    expected = marks.sum(axis=1) + cash
    expected.iloc[0] = initial
    accounts = pd.read_csv(folder / "account_value.csv", index_col="date")
    pd.testing.assert_index_equal(accounts.index, prices.index)
    np.testing.assert_allclose(accounts.account_value, expected, rtol=1e-12)
    np.testing.assert_allclose(accounts.cash.iloc[1:], cash, atol=1e-8, rtol=0)
    np.testing.assert_allclose(accounts.cumulative_cost.iloc[1:], fees, rtol=1e-12)
    index = pd.read_csv(data / "val_index.csv", index_col="date")
    pd.testing.assert_index_equal(index.index, prices.index)
    if not (index.code == "sh.000016").all():
        raise ValueError("Unexpected market index")
    reported = read_json((folder / "metrics.json").read_bytes())
    metrics = {"equal_weight": curve_metrics(expected),
               "market_index": curve_metrics(initial * index.close / index.close.iloc[0])}
    for name, fields in metrics.items():
        for key, value in fields.items():
            np.testing.assert_allclose(reported[name][key], value, rtol=1e-10, atol=1e-12)
    return dict(metrics=metrics, fees=float(fees), residual_cash=float(cash),
                holdings=len(holdings), trades=len(trades),
                max_account_error=float((accounts.account_value - expected).abs().max()))


def check_run(folder, run, models, market):
    require_fields(run, dict(status="completed", split="validation", model_training_run_type="main",
                             annualization=252, risk_free_rate=0), str(folder))
    candidate = models[run["algorithm"], run["seed"]]
    require_fields(run["input_sha256"], dict(model=candidate["model_sha256"],
                                             data=candidate["data_sha256"]), str(folder))
    if run["environment_code_sha256"] != candidate["environment_code_sha256"]:
        raise ValueError(f"Environment mismatch: {folder}")
    for name in ("account_value.csv", "actions.csv", "holdings.csv", "trades.csv", "metrics.json"):
        check_text_hash((folder / name).read_bytes(), run["output_sha256"][name], str(folder / name))
    metrics = reconcile(folder, run, market=market)
    # Cross-check the shared pandas implementation with a separate calculation.
    values = pd.read_csv(folder / "account_value.csv", float_precision="round_trip").account_value.tolist()
    returns = [end / start - 1 for start, end in zip(values, values[1:])]
    volatility = stdev(returns)
    independent = mean(returns) * math.sqrt(252) / volatility if volatility > 1e-12 else None
    if independent is None or metrics["sharpe"] is None:
        if independent != metrics["sharpe"]:
            raise ValueError(f"Undefined Sharpe disagrees: {folder}")
    elif not math.isclose(independent, metrics["sharpe"], abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"Independent Sharpe disagrees: {folder}")
    metrics["independent_sharpe"] = independent
    return metrics


def verify_p3(package, models, market):
    """P3 supplied ledgers for the six base runs and metrics for the simple sweep."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for (algorithm, seed), candidate in models.items():
            if algorithm not in ("ppo", "recurrentppo"):
                continue
            prefix = candidate["validation_path"].split("!", 1)[1]
            run = read_json(package.read(prefix + "/run_manifest.json"))
            for name in ("account_value.csv", "actions.csv", "holdings.csv", "trades.csv", "metrics.json"):
                (folder / name).write_bytes(package.read(f"{prefix}/{name}"))
            check_run(folder, run, models, market)

    groups = defaultdict(dict)
    for member in package.namelist():
        if not member.startswith("protocol/simple_validation/") or not member.endswith("/run_manifest.json"):
            continue
        run = read_json(package.read(member))
        if run["threshold_mode"] == "none":
            continue
        require_fields(run, dict(split="validation", status="completed", threshold_mode="simple",
                                 model_training_run_type="main"), member)
        algorithm, seed = run["algorithm"], run["seed"]
        candidate = models[algorithm, seed]
        require_fields(run["input_sha256"], dict(model=candidate["model_sha256"],
                                                 data=candidate["data_sha256"]), member)
        data = package.read(member.replace("run_manifest.json", "metrics.json"))
        check_text_hash(data, run["output_sha256"]["metrics.json"], member)
        scores = groups[run["threshold_config"]["q_min"]]
        key = f"{algorithm}:{seed}"
        if key in scores:
            raise ValueError(f"Duplicate simple candidate: {member}")
        scores[key] = read_json(data)["strategy"]["sharpe"]

    record = read_json(package.read("protocol/simple_selection.json"))
    registered = {c["q_min"]: c["validation_sharpe"] for c in record["candidates"]}
    expected = {f"{a}:{s}" for a in ("sac", "tqc") for s in SEEDS}
    if set(groups) != {2, 5, 10} or groups != registered:
        raise ValueError("Simple sweep differs from the P3 record")
    means = {}
    for q, scores in groups.items():
        if set(scores) != expected or not all(np.isfinite(v) for v in scores.values()):
            raise ValueError(f"Incomplete simple sweep at {q}")
        means[q] = float(np.mean(list(scores.values())))
    best = max(means.values())
    winner = min(q for q, score in means.items() if best - score <= 1e-9)
    require_fields(record, dict(selection_status="selected", selected_q_min=winner), "P3 selection")
    return dict(mean_sharpe=means, selected_q_min=winner)


def verify_p4(p4, models, market):
    """Recompute all P4 validation ledgers, including rejected and zero-volatility runs."""
    folder = p4 / "03_backtest_data/formal_validation"
    scores = defaultdict(dict)
    seen = set()
    for path in sorted(folder.glob("*/run_manifest.json")):
        run = read_json(path.read_bytes())
        algorithm, seed, mode = run["algorithm"], run["seed"], run["threshold_mode"]
        if algorithm not in ("sac", "tqc") or mode not in ("none", "critic"):
            raise ValueError(f"Unexpected P4 run: {path}")
        threshold = run["threshold_config"].get("delta_threshold")
        key = algorithm, seed, mode, threshold
        if key in seen:
            raise ValueError(f"Duplicate P4 run: {key}")
        seen.add(key)
        metrics = check_run(path.parent, run, models, market)
        if mode == "critic":
            scores[algorithm, threshold][str(seed)] = metrics["sharpe"]
    if len(seen) != 30 or len(scores) != 8:
        raise ValueError("Expected 6 P4 base runs and 24 Critic runs")

    summary = {}
    for algorithm in ("sac", "tqc"):
        record = read_json((folder / f"{algorithm}_selection_record.json").read_bytes())
        means = {}
        for candidate in record["candidates"]:
            threshold = candidate["delta_threshold"]
            actual = scores[algorithm, threshold]
            if set(actual) != {str(s) for s in SEEDS}:
                raise ValueError(f"Missing Critic seeds: {algorithm}, {threshold}")
            for seed, score in actual.items():
                archived = candidate["per_seed_sharpe"][seed]
                if score is None or archived is None:
                    if score != archived:
                        raise ValueError("Undefined Sharpe differs from archive")
                else:
                    np.testing.assert_allclose(score, archived, rtol=0, atol=1e-12)
            means[threshold] = None if None in actual.values() else float(np.mean(list(actual.values())))
        best = max(v for v in means.values() if v is not None)
        winner = min(t for t, v in means.items() if v is not None and best - v <= 1e-9)
        require_fields(record["selected"]["threshold_config"], dict(delta_threshold=winner), algorithm)
        summary[algorithm] = dict(mean_sharpe=means, selected_delta=winner,
                                  undefined=sum(list(scores[algorithm, t].values()).count(None) for t in means))
    return summary


def verify_archives(root, candidates, market):
    models = {(c["algorithm"], c["seed"]): c for c in candidates}
    p4 = root / "final_deliverables/P4"
    with ZipFile(root / PACKAGE) as package:
        simple = verify_p3(package, models, market)
    return dict(simple=simple, critic=verify_p4(p4, models, market), baseline=verify_baseline(p4))
