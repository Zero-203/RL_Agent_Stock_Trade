"""Compare the frozen validation conditions with a separate local replay."""
from __future__ import annotations

import io
import math
from pathlib import Path
import zipfile

import pandas as pd

from ensemble.audit_runs import expected_runs
from ensemble.selection import PACKAGE, check_text_hash, read_json, require_fields


def _archive_folders(root, package):
    for name in package.namelist():
        if not name.endswith("/run_manifest.json"):
            continue
        p3 = name.startswith("P3/") and name.endswith("/validation/run_manifest.json")
        simple = name.startswith("protocol/simple_validation/") and "_simple-" in name
        if p3 or simple:
            yield zipfile.Path(package, name).parent
    base = root / "final_deliverables/P4/03_backtest_data/formal_validation"
    for path in base.glob("*/run_manifest.json"):
        yield path.parent


def _index(folders, expected, *, archive):
    indexed = {}
    for folder in folders:
        manifest = read_json((folder / "run_manifest.json").read_bytes())
        key = manifest["algorithm"], manifest["seed"], manifest["threshold_mode"]
        if key not in expected:
            raise ValueError(f"Unexpected validation condition: {key}")
        params = expected[key]["threshold_config"]
        if archive and key[2] != "none" and manifest["threshold_config"] != params:
            continue  # The archive also contains the other validation grid points.
        if key in indexed:
            raise ValueError(f"Duplicate validation condition: {key}")
        candidate = expected[key]
        require_fields(manifest, dict(
            status="completed", split="validation", model_training_run_type="main",
            threshold_config=params, annualization=252, risk_free_rate=0, deterministic=True,
            environment_code_sha256=candidate["environment_code_sha256"],
            dates=dict(start="2021-01-04", end="2022-12-30", observations=485),
        ), str(folder))
        require_fields(manifest["input_sha256"], dict(
            model=candidate["model_sha256"], data=candidate["data_sha256"],
        ), str(folder))
        indexed[key] = folder, manifest
    if expected.keys() != indexed.keys():
        raise ValueError(f"Missing validation conditions: {sorted(expected.keys() - indexed.keys())}")
    return indexed


def _output(run, name):
    folder, manifest = run
    data = (folder / name).read_bytes()
    check_text_hash(data, manifest["output_sha256"][name], f"{folder}/{name}")
    return data


def _csv(run, name):
    return pd.read_csv(io.BytesIO(_output(run, name)), float_precision="round_trip")


def _actions(run, dates):
    frame = _csv(run, "actions.csv")
    index = pd.MultiIndex.from_product([dates[:-1], run[1]["ordered_tickers"]], names=["date", "tic"])
    frame = frame.set_index(["date", "tic"], verify_integrity=True).sort_index()
    if not frame.index.equals(index.sort_values()):
        raise ValueError(f"Incomplete daily action grid: {run[0]}")
    return frame


def _fills(run, date, quantity):
    trades = _csv(run, "trades.csv")
    group = trades[(trades.date == date) & (trades.environment_requested_shares == quantity)]
    return group.sort_values("sequence")


def _allocation_matches(day, trades, quantity, cash, fee):
    """Reconstruct a feasible allocation. Only positive fills have an observed sequence."""
    orders = day[(day.requested_shares == quantity) & (day.reason != "not_tradable")]
    if trades.tic.duplicated().any() or not set(trades.tic).issubset(orders.index):
        return False
    # Place the unfilled requests last. Their exact order is absent from the trade log.
    order = list(trades.tic) + list(orders.index.difference(trades.tic))
    amounts = trades.set_index("tic").filled_shares
    for ticker in order:
        unit_cost = orders.at[ticker, "adjusted_execution_price"] * (1 + fee)
        filled = min(quantity, int(cash // unit_cost))
        if filled != orders.at[ticker, "executed_shares"] or filled != amounts.get(ticker, 0):
            return False
        cash -= filled * unit_cost
    return (orders.executed_shares < quantity).any()


def _diagnose(row, original, replay):
    old_accounts = _csv(original, "account_value.csv")
    new_accounts = _csv(replay, "account_value.csv")
    dates = old_accounts.date.tolist()
    if len(dates) != 485 or len(set(dates)) != 485 or sorted(dates) != dates or new_accounts.date.tolist() != dates:
        raise ValueError("Validation account calendars differ or contain gaps")
    row["max_account_difference"] = float((old_accounts.account_value - new_accounts.account_value).abs().max())
    old, new = _actions(original, dates), _actions(replay, dates)
    changed = old.executed_shares != new.executed_shares
    row["changed_executions"] = int(changed.sum())
    if not changed.any():
        row["diagnosis"] = "identical_fills"
        return
    date = changed[changed].index[0][0]
    old_day, new_day = old.loc[date], new.loc[date]
    row["first_date"] = date
    row["same_requests"] = old_day.requested_shares.equals(new_day.requested_shares)
    row["diagnosis"] = "other_fill_difference"
    if not row["same_requests"] or not old_day.adjusted_execution_price.equals(new_day.adjusted_execution_price):
        return

    # Buy priority is descending integer size. Examine the first affected size.
    affected = old_day[old_day.executed_shares != new_day.executed_shares]
    quantity = int(affected.requested_shares.max())
    if quantity <= 0 or (old_day.requested_shares == quantity).sum() < 2:
        return
    before, after = _fills(original, date, quantity), _fills(replay, date, quantity)
    if before.empty or after.empty:
        return
    cash = float(before.cash_before.iloc[0])
    row["tied_quantity"] = quantity
    row["archive_cash"] = cash
    row["replay_cash"] = float(after.cash_before.iloc[0])
    for label, trades in (("archive_fills", before), ("replay_fills", after)):
        row[label] = " ".join(f"{t.tic}={t.filled_shares:g}" for t in trades.itertuples())
    fee = original[1]["environment"]["buy_cost_pct"]
    if (math.isclose(cash, row["replay_cash"], abs_tol=1e-7, rel_tol=1e-10)
            and list(before.tic) != list(after.tic)
            and _allocation_matches(old_day, before, quantity, cash, fee)
            and _allocation_matches(new_day, after, quantity, cash, fee)):
        row["diagnosis"] = "consistent_with_cash_limited_tie_order"


def compare(root: Path, runs: Path) -> list[dict]:
    """Return one row per validation condition. Missing archive actions stay null."""
    record = read_json((root / "final_deliverables/P5/selection_v1/selection_record.json").read_bytes())
    expected = expected_runs(root, record)
    if record["status"] != "frozen" or len(expected) != 24:
        raise ValueError("Incomplete frozen candidate grid")
    for condition in expected.values():
        condition["data_sha256"] = record["selected"]["data_sha256"]
        condition["environment_code_sha256"] = record["selected"]["environment_code_sha256"]
    local = _index((p.parent for p in runs.glob("*/run_manifest.json")), expected, archive=False)
    rows = []
    with zipfile.ZipFile(root / PACKAGE) as package:
        archive = _index(_archive_folders(root, package), expected, archive=True)
        for key in sorted(expected):
            algorithm, seed, mode = key
            original, replay = archive[key], local[key]
            for field in ("environment", "ordered_tickers", "execution_timing"):
                if original[1][field] != replay[1][field]:
                    raise ValueError(f"{key}: inconsistent {field}")
            old_score = read_json(_output(original, "metrics.json"))["strategy"]["sharpe"]
            new_score = read_json(_output(replay, "metrics.json"))["strategy"]["sharpe"]
            if old_score is None or not math.isfinite(old_score):
                raise ValueError(f"{key}: frozen validation score missing or invalid")
            if new_score is not None and not math.isfinite(new_score):
                raise ValueError(f"{key}: non-finite replay score")
            row = dict(
                algorithm=algorithm, seed=seed, mode=mode, archive_sharpe=old_score,
                replay_sharpe=new_score, delta=None if new_score is None else new_score - old_score,
                changed_executions=None, first_date=None, diagnosis="archive_actions_unavailable",
                same_requests=None, tied_quantity=None, archive_cash=None, replay_cash=None,
                archive_fills=None, replay_fills=None, max_account_difference=None,
                model_sha256=expected[key]["model_sha256"],
                archive_condition=original[1]["threshold_condition_id"],
                replay_condition=replay[1]["threshold_condition_id"],
            )
            if mode != "simple" or (original[0] / "actions.csv").is_file():
                _diagnose(row, original, replay)
            rows.append(row)
    return rows
