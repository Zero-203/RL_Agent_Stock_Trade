"""Reconcile the frozen, long-only SSE48 backtest ledgers without loading model weights."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.data import bool_column
from backtest.metrics import curve_metrics


def _match(name, actual, expected, *, atol=1e-10):
    left = np.asarray(actual, dtype=float)
    right = np.asarray(expected, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right) & np.isclose(left, right, rtol=1e-10, atol=atol)
    if not valid.all():
        index = int(np.flatnonzero(~valid)[0])
        raise ValueError(f"{name} mismatch at zero-based row {index}")


def _panel(frame, dates, tickers, name):
    expected = pd.MultiIndex.from_product([dates, tickers], names=["date", "tic"])
    indexed = frame.set_index(["date", "tic"], verify_integrity=True)
    if len(indexed) != len(expected) or not indexed.index.isin(expected).all():
        raise ValueError(f"{name}: expected one row per date and ticker")
    return indexed.reindex(expected)


def load_audit_market(path):
    """Read the frozen market once for all runs. The caller verifies the file hash."""
    columns = {"date", "tic", "close", "tradable", "raw_close", "corporate_action_factor",
               "is_suspended", "is_delisted", "feature_available", "macd"}
    frame = pd.read_csv(path, usecols=columns.__contains__, dtype={"date": str, "tic": str},
                        float_precision="round_trip")
    if not {"date", "tic", "close", "tradable"}.issubset(frame.columns):
        raise ValueError("Market requires date, tic, close and tradable")
    frame["tradable"] = bool_column(frame["tradable"], "tradable")
    for flag in ("is_suspended", "is_delisted", "feature_available"):
        if flag in frame:
            unavailable = bool_column(frame[flag], flag)
            if flag == "feature_available":
                unavailable = ~unavailable
            if (unavailable & frame["tradable"]).any():
                raise ValueError(f"Market {flag} contradicts tradable")
    if {"raw_close", "corporate_action_factor"}.issubset(frame.columns):
        _match("adjusted close", frame["close"], frame["raw_close"] * frame["corporate_action_factor"])
    return frame


def _check_market(market, account, tickers, holdings, actions, env):
    quotes = _panel(market, account.index, tickers, "market")
    _match("market close", holdings["adjusted_mark_price"], quotes["close"])
    orders = quotes.loc[actions.index]
    tradable = orders["tradable"]
    requested = actions["requested_shares"]
    executed = actions["executed_shares"]
    if ((~tradable) & (executed != 0)).any():
        raise ValueError("Execution on a non-tradable market row")
    if not (actions["reason"] == "not_tradable").equals((~tradable) & (requested != 0)):
        raise ValueError("not_tradable reason disagrees with market")

    # FinRL also blocks an asset when the first indicator compares equal to True.
    allowed = tradable
    if env.get("tech_indicator_list", [])[:1] == ["macd"] and "macd" in orders:
        allowed = tradable & (orders["macd"] != 1)
        if ((~allowed) & (executed != 0)).any():
            raise ValueError("Execution blocked by FinRL's first-indicator guard")
    sells = allowed & (requested < 0)
    available = holdings.loc[actions.index, "simulated_units"]
    _match("sell capacity", -executed[sells], np.minimum(-requested[sells], available[sells]))
    return allowed


def _check_order_slots(actions, trades, account, allowed, env):
    """A gap in the zero-based trade sequence is an attempted order with no fill."""
    filled = defaultdict(dict)
    for trade in trades.itertuples():
        if type(trade.sequence) is not int or trade.sequence < 0:
            raise ValueError("Invalid trade sequence number")
        filled[trade.date][trade.sequence] = trade
    if allowed is None:
        # Without market data we can still check sequence positions, but cannot
        # distinguish every blocked request from an unaffordable one.
        allowed = pd.Series(False, index=actions.index)
    orders = actions.assign(allowed=allowed)
    for date, day in orders[orders.requested_shares != 0].groupby(level="date"):
        priorities = []
        skipped = defaultdict(list)
        for order in day.itertuples():
            quantity = order.requested_shares
            priorities.append(quantity)
            if order.executed_shares == 0 and quantity > 0:
                price = order.adjusted_execution_price * (1 + env["buy_cost_pct"])
                skipped[quantity].append(price if order.allowed else float("inf"))
        # FinRL sells first, then buys in descending size. For tied, unlogged
        # buys, match blocked/most expensive orders to the earliest gaps. Cash
        # can only decrease during buys, so this tests whether any order fits.
        priorities.sort(key=lambda q: (q > 0, -abs(q)))
        for prices in skipped.values():
            prices.sort()
        cash = account.at[date, "cash"]
        for seq, quantity in enumerate(priorities):
            trade = filled[date].pop(seq, None)
            if trade is not None:
                if trade.environment_requested_shares != quantity:
                    raise ValueError(f"Trade sequence violates priority on {date}")
                cash = trade.cash_after
            elif quantity > 0:
                if not skipped[quantity]:
                    raise ValueError(f"Impossible trade sequence on {date}")
                if cash // skipped[quantity].pop() >= 1:
                    raise ValueError(f"Affordable buy skipped on {date} at sequence {seq}")
        if filled[date]:
            raise ValueError(f"Trade sequence exceeds order count on {date}")


def _actions(actions, manifest):
    mode = manifest["threshold_mode"]
    config = manifest["threshold_config"]
    hmax = manifest["environment"]["hmax"]
    raw = actions["model_action"].to_numpy(dtype=np.float32)
    if not (actions["threshold_mode"] == mode).all() or not (np.abs(raw) <= 1).all():
        raise ValueError("Invalid action mode or model action")
    if mode == "none":
        accepted = np.ones(len(raw), dtype=bool)
    elif mode == "simple":
        accepted = np.abs(np.trunc(raw * hmax)) >= config["q_min"]
    elif mode == "critic":
        columns = ["critic_policy_value", "critic_zero_value", "critic_delta"]
        if (actions[columns].groupby(level="date").nunique(dropna=False) != 1).any().any():
            raise ValueError("Critic decision must apply to the entire action vector")
        delta = actions["critic_policy_value"] - actions["critic_zero_value"]
        _match("critic_delta", actions["critic_delta"], delta, atol=1e-12)
        accepted = delta.to_numpy() > config["delta_threshold"]
    else:
        raise ValueError(f"Unknown threshold mode {mode}")
    filtered = np.where(accepted, raw, np.float32(0))
    if not np.array_equal(bool_column(actions["threshold_accepted"], "threshold_accepted"), accepted):
        raise ValueError("threshold_accepted disagrees with the decision rule")
    if not np.array_equal(actions["thresholded_action"].to_numpy(dtype=np.float32), filtered):
        raise ValueError("thresholded_action disagrees with the decision rule")
    requested = np.trunc(filtered * hmax)
    _match("requested_shares", actions["requested_shares"], requested)
    fills = actions["executed_shares"].to_numpy()
    if not ((fills >= np.minimum(requested, 0)) & (fills <= np.maximum(requested, 0))).all():
        raise ValueError("Fill outside the requested quantity")
    reasons = np.where(fills != requested, "cash_position_or_environment_limit",
                       np.where(requested == 0, "hold_or_integer_rounding", "filled"))
    blocked = (actions["reason"] == "not_tradable") & (requested != 0) & (fills == 0)
    if not np.array_equal(actions["reason"], np.where(blocked, "not_tradable", reasons)):
        raise ValueError("Action reason disagrees with request or fill")
    return float((~accepted).mean())


def _trades(trades, actions, holdings, env):
    # Only filled orders appear in trades.csv, so sequence numbers can have gaps.
    required = {"date", "tic", "valuation_date", "sequence", "side", "environment_requested_shares",
                "filled_shares", "execution_price", "cash_before", "cash_after", "position_before",
                "position_after", "fee", "blocked_by_mask"}
    if missing := required.difference(trades.columns):
        raise ValueError(f"Missing trade columns: {sorted(missing)}")
    filled = actions.loc[actions["executed_shares"] != 0]
    if trades.duplicated(["date", "sequence"]).any() or not trades["side"].isin(["buy", "sell"]).all():
        raise ValueError("Invalid execution sequence or side")
    trades = trades.sort_values(["date", "sequence"]).set_index(["date", "tic"], verify_integrity=True)
    if len(trades) != len(filled) or not trades.index.isin(filled.index).all():
        raise ValueError("Trade identities differ from nonzero action fills")
    if trades.empty:
        return pd.Series(dtype=float), 0.0
    if bool_column(trades["blocked_by_mask"], "blocked_by_mask").any():
        raise ValueError("Blocked order appears in trades")
    filled = filled.loc[trades.index]
    if not trades["valuation_date"].equals(filled["valuation_date"]):
        raise ValueError("Trade valuation_date differs from action")
    buys = trades["side"] == "buy"
    quantity = trades["filled_shares"]
    if not (quantity > 0).all():
        raise ValueError("Trade quantities must be positive")
    signed = quantity.where(buys, -quantity)
    price = trades["execution_price"]
    _match("filled_shares", signed, filled["executed_shares"])
    _match("environment_requested_shares", trades["environment_requested_shares"], filled["requested_shares"])
    _match("execution_price", price, filled["adjusted_execution_price"])
    _match("position_before", trades["position_before"], holdings.loc[trades.index, "simulated_units"])
    _match("position_after", trades["position_after"], trades["position_before"] + signed)
    requested = trades["environment_requested_shares"]
    affordable = trades["cash_before"] // (price * (1 + env["buy_cost_pct"]))
    capacity = np.where(buys, affordable, trades["position_before"])
    _match("fill capacity", quantity, np.minimum(np.abs(requested), capacity))
    turnover = quantity * price
    fees = turnover * np.where(buys, env["buy_cost_pct"], env["sell_cost_pct"])
    _match("fee", trades["fee"], fees, atol=1e-8)
    cash_change = -signed * price - fees
    cash_after = env["initial_amount"] + cash_change.cumsum()
    _match("cash_before", trades["cash_before"], cash_after - cash_change, atol=1e-7)
    _match("cash_after", trades["cash_after"], cash_after, atol=1e-7)
    if (cash_after < -1e-6).any():
        raise ValueError("Negative cash after execution")
    return fees.groupby(level="date").sum(), float(turnover.sum() / env["initial_amount"])


def _reconcile(folder, manifest, market):
    def read(name):
        return pd.read_csv(folder / name, float_precision="round_trip", dtype={"date": str, "tic": str})

    env = manifest["environment"]
    if env.get("turbulence_threshold") is not None:
        raise ValueError("The frozen SSE48 protocol requires disabled risk liquidation")
    account = read("account_value.csv").set_index("date", verify_integrity=True)
    dates = account.index
    if len(dates) < 2 or not dates.is_monotonic_increasing or dates.hasnans:
        raise ValueError("Invalid account calendar")
    if manifest["dates"] != dict(start=dates[0], end=dates[-1], observations=len(dates)):
        raise ValueError("Account dates disagree with manifest")
    tickers = manifest["ordered_tickers"]
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Invalid ticker list")
    holdings = _panel(read("holdings.csv"), dates, tickers, "holdings")
    actions = _panel(read("actions.csv"), dates[:-1], tickers, "actions")
    if not np.array_equal(actions["valuation_date"], np.repeat(dates[1:], len(tickers))):
        raise ValueError("valuation_date must be the next account date")
    rejection = _actions(actions, manifest)
    allowed = _check_market(market, account, tickers, holdings, actions, env) if market is not None else None
    units = holdings["simulated_units"].to_numpy().reshape(len(dates), len(tickers))
    prices = holdings["adjusted_mark_price"].to_numpy().reshape(units.shape)
    if not ((prices > 0) & (units >= 0) & (units == np.trunc(units))).all() or units[0].any():
        raise ValueError("Invalid prices, positions or initial holdings")
    fills = np.diff(units, axis=0)
    _match("executed_shares", actions["executed_shares"], fills.ravel())
    _match("adjusted_execution_price", actions["adjusted_execution_price"], prices[:-1].ravel())
    _match("position_value", holdings["position_value"], (units * prices).ravel())
    trades = read("trades.csv")
    fees, turnover = _trades(trades, actions, holdings, env)
    _check_order_slots(actions, trades, account, allowed, env)

    initial = env["initial_amount"]
    costs = np.r_[0.0, fees.reindex(dates[:-1], fill_value=0.0).cumsum()]
    cash = initial - np.r_[0.0, (fills * prices[:-1]).sum(axis=1).cumsum()] - costs
    invested = (units * prices).sum(axis=1)
    total = cash + invested
    _match("cash", account["cash"], cash, atol=1e-7)
    _match("cumulative_cost", account["cumulative_cost"], costs, atol=1e-7)
    _match("holdings_value", account["holdings_value"], invested)
    _match("account_value", account["account_value"], total)
    _match("gross_exposure", account["gross_exposure"], invested / total)
    # Compute returns from the reconciled stored series to preserve the runner's rounding.
    values = account["account_value"]
    _match("nav", account["nav"], values / initial)
    _match("drawdown", account["drawdown"], values / values.cummax() - 1)
    if not pd.isna(account["daily_return"].iloc[0]):
        raise ValueError("The initial account has no return interval")
    _match("daily_return", account["daily_return"].iloc[1:], values.pct_change().iloc[1:])
    metrics = curve_metrics(values, manifest["annualization"], manifest["risk_free_rate"])
    metrics.update(
        cumulative_cost=float(costs[-1]),
        trade_count=len(trades),
        mean_gross_exposure=float((invested / total).mean()),
        gross_turnover=turnover,
        threshold_asset_rejection_rate=rejection,
        threshold_vector_rejection_rate=rejection if manifest["threshold_mode"] == "critic" else None,
    )
    reported = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))["strategy"]
    for name, value in metrics.items():
        recorded = reported[name]
        if value is None:
            if recorded is not None:
                raise ValueError(f"Expected null for {name}")
        elif isinstance(recorded, bool) or not isinstance(recorded, (int, float)):
            raise ValueError(f"Expected numeric {name}")
        else:
            _match(name, recorded, value)
    return metrics


def reconcile(folder: Path, manifest: dict, market=None) -> dict:
    """Reconcile one run, optionally against the frame returned by load_audit_market."""
    try:
        return _reconcile(Path(folder), manifest, market)
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as error:
        raise ValueError(f"{folder}: {error}") from error
