"""Deterministic validation-set Critic threshold diagnostics, candidate filtering, and selection.

Supports two versioned rules:
- ``p4_val_sharpe_v1`` (Stage-1 baseline compatibility): requires complete seed coverage
  and finite non-null validation ``sharpe`` on every seed; ranks by mean ``sharpe`` with
  lower ``delta_threshold`` tie-break.
- ``p4_val_closed_loop_v2`` (Stage-2 T27/T30 closed-loop rule): inspects ``day0_delta``,
  closed-loop ``entry_status`` (``immediate_entry``, ``delayed_entry``, ``full_cash``),
  ``first_trade_date``, ``active_trade_sessions``, ``vector_rejection_rate``, and
  ``mean_exposure`` across all seeds; explicitly disqualifies ``full_cash``, near-cash
  (``mean_exposure < min_mean_exposure`` or ``active_trade_sessions < min_active_sessions``),
  excessive rejection (``vector_rejection_rate > max_rejection_rate``), and trivial
  under-filtering (``mean_vector_rejection_rate < min_rejection_rate``) before ranking
  eligible candidates by mean validation ``sharpe``.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from backtest.data import write_json
from backtest.metrics import curve_metrics, portfolio_metrics
from backtest.runner import threshold_identity
from thresholds.critic import RULE, SUMMARIES, apply_critic_threshold

SELECTION_RULE_VERSION = "p4_val_sharpe_v1"
STAGE2_SELECTION_RULE_VERSION = "p4_val_closed_loop_v2"
SUPPORTED_SELECTION_RULES = (SELECTION_RULE_VERSION, STAGE2_SELECTION_RULE_VERSION)


def _is_valid_sharpe(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def probe_critic_threshold_closed_loop(
    model,
    env,
    *,
    algorithm: str,
    summary: str | None = None,
    delta_threshold: float | None = None,
    seed: int = 0,
    ordered_tickers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run one deterministic closed-loop replay on ``env`` and return entry/exposure/rejection diagnostics."""
    algo = algorithm.lower().strip()
    if algo not in SUMMARIES:
        raise ValueError(f"Unsupported algorithm {algorithm!r} for Critic closed-loop probe")
    eff_summary = summary or ("min_q" if algo == "sac" else "truncated_quantile_mean")
    if eff_summary not in SUMMARIES[algo]:
        raise ValueError(f"Unsupported summary {eff_summary!r} for {algo}")

    obs, _ = env.reset(seed=int(seed))
    dates = env.df["date"].drop_duplicates().tolist() if hasattr(env, "df") else []
    tickers = (
        list(ordered_tickers)
        if ordered_tickers is not None
        else (sorted(env.df["tic"].astype(str).unique().tolist()) if hasattr(env, "df") and "tic" in env.df else [])
    )
    n = int(getattr(env, "stock_dim", len(tickers)))
    if not tickers:
        tickers = [f"asset_{i}" for i in range(n)]
    max_steps = (len(dates) - 1) if len(dates) > 1 else None

    init_prices = np.asarray(env.state[1 : 1 + n], dtype=float).copy()
    low_mask = init_prices < 5.0
    high_mask = init_prices > 100.0

    accounts: list[dict[str, Any]] = []
    holdings: list[dict[str, Any]] = []

    def record_snapshot(date_label: str) -> None:
        cash = float(env.state[0])
        prices = np.asarray(env.state[1 : 1 + n], dtype=float)
        positions = np.asarray(env.state[1 + n : 1 + 2 * n], dtype=float)
        pos_val = prices * positions
        hold_total = float(pos_val.sum())
        tot = cash + hold_total
        accounts.append(
            {
                "date": date_label,
                "cash": cash,
                "holdings_value": hold_total,
                "account_value": tot,
                "gross_exposure": hold_total / tot if tot > 0.0 else 0.0,
            }
        )
        for idx, tic in enumerate(tickers):
            holdings.append(
                {
                    "date": date_label,
                    "tic": tic,
                    "simulated_units": float(positions[idx]),
                    "adjusted_mark_price": float(prices[idx]),
                    "position_value": float(pos_val[idx]),
                }
            )

    record_snapshot(dates[0] if dates else "0")

    day0_delta: float | None = None
    day0_rejected = False
    rejected_days = 0
    trade_count = 0
    active_trade_sessions = 0
    first_trade_session: int | None = None
    first_trade_date: str | None = None
    deltas: list[float] = []
    abs_actions: list[np.ndarray] = []
    simple_preview_counts = {
        a_min: {"total": 0, "natural_zero": 0, "filtered_nonzero_shares": 0}
        for a_min in (0.05, 0.10, 0.20)
    }

    action_to_shares = getattr(env, "action_to_shares", None)
    step_idx = 0
    while max_steps is None or step_idx < max_steps:
        obs_arr = np.asarray(obs, dtype=np.float32)
        raw_action, _ = model.predict(obs_arr, deterministic=True)
        act_arr = np.asarray(raw_action, dtype=np.float32).reshape(n)
        abs_actions.append(np.abs(act_arr))

        # Evaluate Critic delta at current closed-loop state
        eval_thr = -1e12 if delta_threshold is None else float(delta_threshold)
        post_action, info = apply_critic_threshold(
            act_arr,
            {"rule": RULE, "summary": eff_summary, "delta_threshold": eval_thr},
            model=model,
            obs=obs_arr,
            algorithm=algo,
        )
        cur_delta = float(info["critic_delta"])
        deltas.append(cur_delta)
        if step_idx == 0:
            day0_delta = cur_delta
            day0_rejected = False if delta_threshold is None else (not bool(info["accepted"]))

        if delta_threshold is None:
            exec_action = act_arr
            if action_to_shares is not None:
                req_raw = np.asarray(action_to_shares(act_arr), dtype=np.int64)
                for a_min, bucket in simple_preview_counts.items():
                    bucket["total"] += n
                    nat_zero = np.abs(req_raw) < 1
                    bucket["natural_zero"] += int(nat_zero.sum())
                    bucket["filtered_nonzero_shares"] += int(((~nat_zero) & (np.abs(act_arr) < a_min)).sum())
        else:
            exec_action = post_action
            if not bool(info["accepted"]):
                rejected_days += 1

        before_pos = np.asarray(env.state[1 + n : 1 + 2 * n], dtype=float).copy()
        obs, _, terminated, truncated, _ = env.step(exec_action.copy())
        after_pos = np.asarray(env.state[1 + n : 1 + 2 * n], dtype=float)
        fills = after_pos - before_pos
        filled_assets = int(np.count_nonzero(np.abs(fills) > 1e-9))
        if filled_assets > 0:
            trade_count += filled_assets
            active_trade_sessions += 1
            if first_trade_session is None:
                first_trade_session = step_idx
                first_trade_date = dates[step_idx] if step_idx < len(dates) else str(step_idx)

        val_label = dates[step_idx + 1] if (step_idx + 1) < len(dates) else str(step_idx + 1)
        record_snapshot(val_label)
        step_idx += 1
        if terminated or truncated:
            break

    account_df = pd.DataFrame(accounts)
    holdings_df = pd.DataFrame(holdings)
    cm = curve_metrics(account_df["account_value"])
    pm = portfolio_metrics(account_df, holdings_df)

    # Price-bucket weight diagnostics (G2A Gate 2: <5 CNY and >100 CNY stocks)
    pos_pivot = holdings_df.pivot(index="date", columns="tic", values="position_value").loc[account_df["date"]]
    pos_pivot = pos_pivot[tickers]
    weights_mat = pos_pivot.to_numpy(dtype=float) / account_df["account_value"].to_numpy(dtype=float)[:, None]
    low_group_weight_mean = float(weights_mat[:, low_mask].sum(axis=1).mean()) if low_mask.any() else 0.0
    high_group_weight_mean = float(weights_mat[:, high_mask].sum(axis=1).mean()) if high_mask.any() else 0.0
    low_max_stock_weight_mean = float(weights_mat[:, low_mask].mean(axis=0).max()) if low_mask.any() else 0.0
    high_max_stock_weight_mean = float(weights_mat[:, high_mask].mean(axis=0).max()) if high_mask.any() else 0.0

    if trade_count == 0:
        entry_status = "full_cash"
    elif day0_rejected or (first_trade_session is not None and first_trade_session > 0):
        entry_status = "delayed_entry"
    else:
        entry_status = "immediate_entry"

    total_sessions = max(1, step_idx)
    result: dict[str, Any] = {
        "algorithm": algo,
        "summary": eff_summary,
        "seed": int(seed),
        "threshold_mode": "none" if delta_threshold is None else "critic",
        "delta_threshold": None if delta_threshold is None else float(delta_threshold),
        "decision_sessions": int(step_idx),
        "day0_delta": day0_delta,
        "day0_rejected": bool(day0_rejected),
        "entry_status": entry_status,
        "first_trade_session": first_trade_session,
        "first_trade_date": first_trade_date,
        "active_trade_sessions": int(active_trade_sessions),
        "trade_count": int(trade_count),
        "vector_rejection_rate": 0.0 if delta_threshold is None else float(rejected_days / total_sessions),
        "sharpe": cm["sharpe"],
        "total_return": float(cm["total_return"]),
        "annual_return": float(cm["annual_return"]),
        "annual_volatility": cm["annual_volatility"],
        "max_drawdown": float(cm["max_drawdown"]),
        "effective_n": pm["effective_n"],
        "top1_weight_mean": float(pm["top1_weight_mean"]),
        "top5_weight_mean": float(pm["top5_weight_mean"]),
        "mean_exposure": float(pm["mean_exposure"]),
        "price_bucket_diagnostics": {
            "low_price_lt_5_count": int(low_mask.sum()),
            "low_price_lt_5_tickers": [tickers[i] for i in np.flatnonzero(low_mask)],
            "low_price_group_weight_mean": low_group_weight_mean,
            "low_price_top_single_weight_mean": low_max_stock_weight_mean,
            "high_price_gt_100_count": int(high_mask.sum()),
            "high_price_gt_100_tickers": [tickers[i] for i in np.flatnonzero(high_mask)],
            "high_price_group_weight_mean": high_group_weight_mean,
            "high_price_top_single_weight_mean": high_max_stock_weight_mean,
        },
    }

    if delta_threshold is None and deltas:
        d_arr = np.asarray(deltas, dtype=np.float64)
        a_arr = np.concatenate(abs_actions) if abs_actions else np.zeros(1, dtype=np.float64)
        q_levels = (0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95)
        result["unthresholded_delta_distribution"] = {
            "min": float(d_arr.min()),
            "mean": float(d_arr.mean()),
            "std": float(d_arr.std(ddof=1)) if len(d_arr) > 1 else 0.0,
            "max": float(d_arr.max()),
            "positive_fraction": float((d_arr > 0.0).mean()),
            "quantiles": {f"p{int(round(q * 100)):02d}": float(np.quantile(d_arr, q)) for q in q_levels},
        }
        result["action_magnitude_distribution"] = {
            "mean_abs": float(a_arr.mean()),
            "p50": float(np.quantile(a_arr, 0.50)),
            "p75": float(np.quantile(a_arr, 0.75)),
            "p90": float(np.quantile(a_arr, 0.90)),
            "p95": float(np.quantile(a_arr, 0.95)),
            "p99": float(np.quantile(a_arr, 0.99)),
            "max": float(a_arr.max()),
            "fraction_abs_ge_0p05": float((a_arr >= 0.05).mean()),
            "fraction_abs_ge_0p10": float((a_arr >= 0.10).mean()),
            "fraction_abs_ge_0p20": float((a_arr >= 0.20).mean()),
        }
        if action_to_shares is not None:
            preview = {}
            for a_min, bucket in simple_preview_counts.items():
                tot_pairs = max(1, bucket["total"])
                preview[f"a_min_{a_min:.2f}"] = {
                    "a_min": a_min,
                    "natural_zero_rounding_rate": float(bucket["natural_zero"] / tot_pairs),
                    "active_notional_filter_rate": float(bucket["filtered_nonzero_shares"] / tot_pairs),
                    "combined_zeroed_rate": float((bucket["natural_zero"] + bucket["filtered_nonzero_shares"]) / tot_pairs),
                }
            result["stage2_simple_threshold_preview"] = preview
    return result


def propose_stage2_critic_candidates(
    model,
    env_factory: Callable[[], Any],
    *,
    algorithm: str,
    summary: str | None = None,
    seed: int = 0,
    ordered_tickers: Sequence[str] | None = None,
    max_candidates: int = 4,
    min_rejection_rate: float = 0.05,
    max_rejection_rate: float = 0.85,
    min_mean_exposure: float = 0.05,
) -> dict[str, Any]:
    """Scan validation trajectory and propose closed-loop-verified Critic candidate thresholds (T27).

    Excludes a-priori determinable full-rejection (``full_cash``) and near-cash / excessive-rejection
    candidates, returning up to ``max_candidates`` thresholds prioritized within G2's ``[5%, 85%]``
    active rejection band.
    """
    if max_candidates < 1:
        raise ValueError("max_candidates must be >= 1")
    if not (0.0 <= min_rejection_rate <= max_rejection_rate <= 1.0):
        raise ValueError("Rejection rate bounds must satisfy 0 <= min_rejection_rate <= max_rejection_rate <= 1")

    algo = algorithm.lower().strip()
    eff_summary = summary or ("min_q" if algo == "sac" else "truncated_quantile_mean")

    base_probe = probe_critic_threshold_closed_loop(
        model,
        env_factory(),
        algorithm=algo,
        summary=eff_summary,
        delta_threshold=None,
        seed=seed,
        ordered_tickers=ordered_tickers,
    )
    dist = base_probe.get("unthresholded_delta_distribution", {})
    q_map = dist.get("quantiles", {})
    day0 = base_probe.get("day0_delta")

    raw_values: list[float] = [0.0]
    for q_key in ("p10", "p15", "p25", "p35", "p50", "p65", "p75", "p85", "p90"):
        if q_key in q_map and math.isfinite(float(q_map[q_key])):
            raw_values.append(float(q_map[q_key]))
    if day0 is not None and math.isfinite(float(day0)):
        d0 = float(day0)
        # Include sub-day0 anchors so full-cash Day-0 bottlenecks do not wipe out all positive candidates
        for frac in (0.25, 0.50, 0.75, 0.92):
            raw_values.append(d0 * frac)
        if d0 > 0:
            raw_values.append(min(d0 - 1e-5, d0 * 0.98))

    dedup_candidates = sorted({round(float(v), 5) for v in raw_values if math.isfinite(float(v))})

    probed_candidates: list[dict[str, Any]] = []
    for thr in dedup_candidates:
        probe = probe_critic_threshold_closed_loop(
            model,
            env_factory(),
            algorithm=algo,
            summary=eff_summary,
            delta_threshold=thr,
            seed=seed,
            ordered_tickers=ordered_tickers,
        )
        rej = float(probe["vector_rejection_rate"])
        exp = float(probe["mean_exposure"])
        if probe["entry_status"] == "full_cash" or not _is_valid_sharpe(probe["sharpe"]):
            status = "excluded_full_cash"
        elif exp < min_mean_exposure or rej > max_rejection_rate:
            status = "excluded_near_cash_or_excessive_rejection"
        elif rej < min_rejection_rate:
            status = "eligible_below_g2_rejection_band"
        else:
            status = "eligible_in_g2_band"
        probed_candidates.append(
            {
                "delta_threshold": thr,
                "candidate_status": status,
                "in_g2_rejection_band": bool(status == "eligible_in_g2_band"),
                "day0_rejected": probe["day0_rejected"],
                "entry_status": probe["entry_status"],
                "first_trade_session": probe["first_trade_session"],
                "first_trade_date": probe["first_trade_date"],
                "active_trade_sessions": probe["active_trade_sessions"],
                "trade_count": probe["trade_count"],
                "vector_rejection_rate": rej,
                "mean_exposure": exp,
                "effective_n": probe["effective_n"],
                "top1_weight_mean": probe["top1_weight_mean"],
                "sharpe": probe["sharpe"],
                "total_return": probe["total_return"],
            }
        )

    in_band = [c for c in probed_candidates if c["candidate_status"] == "eligible_in_g2_band"]
    low_band = [c for c in probed_candidates if c["candidate_status"] == "eligible_below_g2_rejection_band"]

    chosen: list[dict[str, Any]] = []
    if len(in_band) <= max_candidates:
        chosen.extend(in_band)
    else:
        # Evenly space across the active G2 rejection band
        idxs = np.linspace(0, len(in_band) - 1, max_candidates).round().astype(int)
        seen_idx: set[int] = set()
        for idx in idxs:
            if int(idx) not in seen_idx:
                chosen.append(in_band[int(idx)])
                seen_idx.add(int(idx))

    if len(chosen) < max_candidates and low_band:
        # Prefer 0.0 first if non-degenerate, then highest rejection below band
        low_sorted = sorted(low_band, key=lambda c: (0 if abs(c["delta_threshold"]) < 1e-12 else 1, -c["vector_rejection_rate"]))
        for cand in low_sorted:
            if len(chosen) >= max_candidates:
                break
            if all(c["delta_threshold"] != cand["delta_threshold"] for c in chosen):
                chosen.append(cand)

    chosen.sort(key=lambda c: c["delta_threshold"])
    return {
        "algorithm": algo,
        "rule": RULE,
        "summary": eff_summary,
        "seed": int(seed),
        "g2_gate_checks": {
            "top1_lt_20pct": bool(base_probe["top1_weight_mean"] < 0.20),
            "effective_n_ge_10": bool(base_probe["effective_n"] is not None and base_probe["effective_n"] >= 10.0),
            "low_price_2_to_5pct_or_above": bool(base_probe["price_bucket_diagnostics"]["low_price_group_weight_mean"] >= 0.02),
            "high_price_2_to_5pct_or_above": bool(base_probe["price_bucket_diagnostics"]["high_price_group_weight_mean"] >= 0.02),
            "at_least_2_nonzero_g2_band_candidates": bool(sum(1 for c in in_band if abs(c["delta_threshold"]) > 1e-12) >= 2),
        },
        "unthresholded_baseline": base_probe,
        "recommended_candidates": [c["delta_threshold"] for c in chosen],
        "recommended_candidate_details": chosen,
        "all_probed_candidates": probed_candidates,
    }


def extract_manifest_closed_loop_diagnostics(manifest_path: Path) -> dict[str, Any]:
    """Read closed-loop entry, rejection, and portfolio diagnostics from a backtest output folder."""
    run_dir = manifest_path.parent
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["strategy"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mode = manifest.get("threshold_mode") or "none"

    trade_count = int(metrics.get("trade_count", 0))
    mean_exposure = metrics.get("mean_exposure")
    if mean_exposure is None:
        mean_exposure = metrics.get("mean_gross_exposure", 0.0)
    mean_exposure = float(mean_exposure or 0.0)

    day0_delta: float | None = None
    day0_rejected = False
    decision_dates: list[str] = []
    actions_csv = run_dir / "actions.csv"
    if actions_csv.is_file():
        act_df = pd.read_csv(
            actions_csv,
            usecols=lambda col: col in {"date", "threshold_accepted", "critic_delta"},
        )
        if len(act_df) > 0:
            decision_dates = act_df["date"].astype(str).drop_duplicates().tolist()
            first_row = act_df.iloc[0]
            if "critic_delta" in act_df.columns and pd.notna(first_row.get("critic_delta")):
                day0_delta = float(first_row["critic_delta"])
            if mode == "critic" and "threshold_accepted" in act_df.columns:
                day0_rejected = not bool(first_row["threshold_accepted"])

    first_trade_date: str | None = None
    first_trade_session: int | None = None
    active_trade_sessions = 0
    trades_csv = run_dir / "trades.csv"
    if trades_csv.is_file():
        tr_df = pd.read_csv(trades_csv)
        if "filled_shares" in tr_df.columns:
            tr_df = tr_df.loc[tr_df["filled_shares"] != 0]
        if len(tr_df) > 0 and "date" in tr_df.columns:
            trade_dates = sorted(tr_df["date"].astype(str).unique().tolist())
            active_trade_sessions = len(trade_dates)
            first_trade_date = trade_dates[0]
            if decision_dates and first_trade_date in decision_dates:
                first_trade_session = decision_dates.index(first_trade_date)
            else:
                first_trade_session = 0
    elif trade_count > 0:
        # Synthetic unit-test manifests without trades.csv
        active_trade_sessions = 1
        first_trade_session = 0

    if trade_count == 0:
        entry_status = "full_cash"
    elif day0_rejected or (first_trade_session is not None and first_trade_session > 0):
        entry_status = "delayed_entry"
    else:
        entry_status = "immediate_entry"

    return {
        "sharpe": metrics.get("sharpe"),
        "total_return": float(metrics["total_return"]),
        "max_drawdown": float(metrics["max_drawdown"]),
        "trade_count": trade_count,
        "vector_rejection_rate": metrics.get("threshold_vector_rejection_rate"),
        "mean_exposure": mean_exposure,
        "effective_n": metrics.get("effective_n"),
        "top1_weight_mean": metrics.get("top1_weight_mean"),
        "top5_weight_mean": metrics.get("top5_weight_mean"),
        "day0_delta": day0_delta,
        "day0_rejected": bool(day0_rejected),
        "entry_status": entry_status,
        "first_trade_session": first_trade_session,
        "first_trade_date": first_trade_date,
        "active_trade_sessions": int(active_trade_sessions),
    }


def select_critic_threshold(
    manifest_paths: Sequence[str | Path],
    *,
    algorithm: str,
    expected_seeds: Sequence[int] | None = None,
    tie_tolerance: float = 1e-9,
    output_path: str | Path | None = None,
    rule_version: str = SELECTION_RULE_VERSION,
    min_rejection_rate: float = 0.05,
    max_rejection_rate: float = 0.85,
    min_mean_exposure: float = 0.05,
    min_active_sessions: int = 1,
    fold_name: str | None = None,
) -> dict[str, Any]:
    """Select and freeze one Critic threshold condition from validation manifests."""
    algo = algorithm.lower().strip()
    if algo not in ("sac", "tqc"):
        raise ValueError(f"Critic threshold selection supports only 'sac' or 'tqc', got {algorithm!r}")
    if rule_version not in SUPPORTED_SELECTION_RULES:
        raise ValueError(f"Unsupported rule_version {rule_version!r}; expected one of {SUPPORTED_SELECTION_RULES}")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0.0:
        raise ValueError("tie_tolerance must be finite and >= 0")
    if not (0.0 <= min_rejection_rate <= max_rejection_rate <= 1.0):
        raise ValueError("Invalid rejection rate bounds")
    if not math.isfinite(min_mean_exposure) or not (0.0 <= min_mean_exposure <= 1.0):
        raise ValueError("min_mean_exposure must be in [0, 1]")
    if int(min_active_sessions) < 0:
        raise ValueError("min_active_sessions must be >= 0")
    if not manifest_paths:
        raise ValueError("At least one validation run_manifest.json is required")

    is_v2_rule = rule_version == STAGE2_SELECTION_RULE_VERSION

    records: list[dict[str, Any]] = []
    for raw_path in manifest_paths:
        path = Path(raw_path).resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            raise ValueError(f"Cannot select from incomplete backtest run: {path}")
        if manifest.get("split") != "validation":
            raise ValueError(
                f"Selection strictly requires split='validation', got {manifest.get('split')!r} in {path}"
            )
        if manifest.get("algorithm", "").lower() != algo:
            continue

        mode = manifest.get("threshold_mode") or "none"
        if mode not in ("none", "critic"):
            continue
        if mode != "none" and not manifest.get("threshold_implementation_sha256"):
            raise ValueError(f"Threshold run missing implementation hash: {path}")
        condition = threshold_identity(
            mode,
            manifest.get("threshold_config"),
            manifest.get("threshold_implementation_sha256"),
        )
        for key in ("threshold_contract_version", "threshold_condition_id", "threshold_condition_sha256"):
            if key in manifest and manifest[key] != condition[key]:
                raise ValueError(f"Threshold condition identity mismatch ({key}) in {path}")

        diag = extract_manifest_closed_loop_diagnostics(path)
        records.append(
            {
                "seed": int(manifest["seed"]),
                "dataset_name": manifest.get("dataset_name"),
                "mode": mode,
                "condition_id": condition["threshold_condition_id"],
                "condition_sha256": condition["threshold_condition_sha256"],
                "threshold_config": condition["threshold_config"],
                "threshold_implementation_sha256": condition["threshold_implementation_sha256"],
                "model_sha256": manifest["input_sha256"]["model"],
                "data_sha256": manifest["input_sha256"]["data"],
                "environment": json.dumps(manifest["environment"], sort_keys=True),
                "environment_code_sha256": json.dumps(manifest.get("environment_code_sha256", {}), sort_keys=True),
                "run_type": manifest.get("model_training_run_type", "unknown"),
                "annualization": int(manifest["annualization"]),
                "risk_free_rate": float(manifest["risk_free_rate"]),
                "manifest_path": str(path),
                **diag,
            }
        )

    if not records:
        raise ValueError(f"No validation manifests matched algorithm={algo!r}")

    # Enforce cross-run comparability
    for field in ("data_sha256", "environment", "environment_code_sha256", "run_type", "annualization", "risk_free_rate"):
        if len({r[field] for r in records}) != 1:
            raise ValueError(f"Incomparable validation runs: {field} differs across manifests")

    seen_keys: set[tuple[int, str]] = set()
    model_by_seed: dict[int, str] = {}
    for rec in records:
        dup_key = (rec["seed"], rec["condition_sha256"])
        if dup_key in seen_keys:
            raise ValueError(f"Duplicate validation run for seed={rec['seed']} condition={rec['condition_id']}")
        seen_keys.add(dup_key)
        prev_model = model_by_seed.setdefault(rec["seed"], rec["model_sha256"])
        if prev_model != rec["model_sha256"]:
            raise ValueError(f"Seed {rec['seed']} mixes different model hashes across paired runs")

    observed_seeds = sorted(model_by_seed)
    required_seeds = sorted(int(s) for s in expected_seeds) if expected_seeds is not None else observed_seeds
    if not required_seeds:
        raise ValueError("Seed set cannot be empty")

    critic_records = [r for r in records if r["mode"] == "critic"]
    if not critic_records:
        raise ValueError(f"No threshold_mode='critic' candidate runs provided for {algo!r}")

    impl_hashes = {r["threshold_implementation_sha256"] for r in critic_records}
    if len(impl_hashes) != 1:
        raise ValueError("Critic candidates were evaluated with different threshold implementations")

    none_records = [r for r in records if r["mode"] == "none"]
    baseline_summary: dict[str, Any] | None = None
    if none_records:
        none_sorted = sorted(none_records, key=lambda x: x["seed"])
        by_seed = {str(r["seed"]): r["sharpe"] for r in none_sorted}
        valid_vals = [float(v) for v in by_seed.values() if _is_valid_sharpe(v)]
        baseline_summary = {
            "per_seed_sharpe": by_seed,
            "mean_sharpe": float(np.mean(valid_vals)) if len(valid_vals) == len(required_seeds) else None,
            "mean_total_return": float(np.mean([r["total_return"] for r in none_sorted])),
            "mean_exposure": float(np.mean([r["mean_exposure"] for r in none_sorted])),
            "per_seed_diagnostics": {
                str(r["seed"]): {
                    "sharpe": r["sharpe"],
                    "total_return": r["total_return"],
                    "max_drawdown": r["max_drawdown"],
                    "trade_count": r["trade_count"],
                    "active_trade_sessions": r["active_trade_sessions"],
                    "mean_exposure": r["mean_exposure"],
                    "effective_n": r["effective_n"],
                    "top1_weight_mean": r["top1_weight_mean"],
                }
                for r in none_sorted
            },
        }

    # Group critic runs by condition_sha256
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in critic_records:
        grouped.setdefault(rec["condition_sha256"], []).append(rec)

    candidates: list[dict[str, Any]] = []
    for cond_sha, group in grouped.items():
        group_sorted = sorted(group, key=lambda x: x["seed"])
        first = group_sorted[0]
        cfg = first["threshold_config"]
        delta_threshold = float(cfg["delta_threshold"])
        seed_map = {r["seed"]: r for r in group_sorted}

        missing_seeds = [s for s in required_seeds if s not in seed_map]
        extra_seeds = [s for s in seed_map if s not in required_seeds]
        invalid_sharpe_seeds = [
            s for s in required_seeds if s in seed_map and not _is_valid_sharpe(seed_map[s]["sharpe"])
        ]
        full_cash_seeds = [
            s for s in required_seeds if s in seed_map and seed_map[s]["entry_status"] == "full_cash"
        ]
        day0_rejected_seeds = [
            s for s in required_seeds if s in seed_map and seed_map[s]["day0_rejected"]
        ]
        delayed_entry_seeds = [
            s for s in required_seeds if s in seed_map and seed_map[s]["entry_status"] == "delayed_entry"
        ]
        near_cash_seeds = [
            s
            for s in required_seeds
            if s in seed_map
            and (
                float(seed_map[s]["mean_exposure"]) < min_mean_exposure
                or int(seed_map[s]["active_trade_sessions"]) < int(min_active_sessions)
            )
        ]
        excessive_rej_seeds = [
            s
            for s in required_seeds
            if s in seed_map
            and seed_map[s]["vector_rejection_rate"] is not None
            and float(seed_map[s]["vector_rejection_rate"]) > max_rejection_rate
        ]

        rej_vals = [
            float(r["vector_rejection_rate"])
            for r in group_sorted
            if r["vector_rejection_rate"] is not None and math.isfinite(float(r["vector_rejection_rate"]))
        ]
        mean_rej = float(np.mean(rej_vals)) if rej_vals else None
        mean_exp = float(np.mean([r["mean_exposure"] for r in group_sorted]))

        if missing_seeds or extra_seeds:
            eligible = False
            reason = f"seed_mismatch(missing={missing_seeds}, extra={extra_seeds})"
            mean_sharpe = None
            std_sharpe = None
        elif is_v2_rule and full_cash_seeds:
            eligible = False
            reason = f"full_cash_on_seeds={full_cash_seeds}"
            mean_sharpe = None
            std_sharpe = None
        elif invalid_sharpe_seeds:
            eligible = False
            reason = f"null_or_nonfinite_sharpe_on_seeds={invalid_sharpe_seeds}"
            mean_sharpe = None
            std_sharpe = None
        elif is_v2_rule and near_cash_seeds:
            eligible = False
            reason = f"near_cash_exposure_or_active_days_on_seeds={near_cash_seeds}"
            sharpes = np.array([float(seed_map[s]["sharpe"]) for s in required_seeds], dtype=np.float64)
            mean_sharpe = float(sharpes.mean())
            std_sharpe = float(sharpes.std(ddof=1)) if len(sharpes) > 1 else 0.0
        elif is_v2_rule and excessive_rej_seeds:
            eligible = False
            reason = f"excessive_rejection_above_{max_rejection_rate:.2f}_on_seeds={excessive_rej_seeds}"
            sharpes = np.array([float(seed_map[s]["sharpe"]) for s in required_seeds], dtype=np.float64)
            mean_sharpe = float(sharpes.mean())
            std_sharpe = float(sharpes.std(ddof=1)) if len(sharpes) > 1 else 0.0
        elif is_v2_rule and (mean_rej is None or mean_rej < min_rejection_rate):
            eligible = False
            reason = f"insufficient_mean_rejection_below_{min_rejection_rate:.2f}(got={mean_rej})"
            sharpes = np.array([float(seed_map[s]["sharpe"]) for s in required_seeds], dtype=np.float64)
            mean_sharpe = float(sharpes.mean())
            std_sharpe = float(sharpes.std(ddof=1)) if len(sharpes) > 1 else 0.0
        else:
            sharpes = np.array([float(seed_map[s]["sharpe"]) for s in required_seeds], dtype=np.float64)
            eligible = True
            reason = None
            mean_sharpe = float(sharpes.mean())
            std_sharpe = float(sharpes.std(ddof=1)) if len(sharpes) > 1 else 0.0

        cand_entry: dict[str, Any] = {
            "threshold_condition_id": first["condition_id"],
            "threshold_condition_sha256": cond_sha,
            "threshold_config": cfg,
            "summary": cfg.get("summary"),
            "delta_threshold": delta_threshold,
            "eligible": eligible,
            "ineligible_reason": reason,
            "per_seed_sharpe": {str(r["seed"]): r["sharpe"] for r in group_sorted},
            "mean_sharpe": mean_sharpe,
            "std_sharpe": std_sharpe,
            "mean_total_return": float(np.mean([r["total_return"] for r in group_sorted])),
            "mean_vector_rejection_rate": mean_rej,
            "mean_exposure": mean_exp,
            "closed_loop_summary": {
                "day0_rejected_seeds": day0_rejected_seeds,
                "delayed_entry_seeds": delayed_entry_seeds,
                "full_cash_seeds": full_cash_seeds,
                "near_cash_seeds": near_cash_seeds,
                "excessive_rejection_seeds": excessive_rej_seeds,
                "per_seed": {
                    str(r["seed"]): {
                        "day0_delta": r["day0_delta"],
                        "day0_rejected": r["day0_rejected"],
                        "entry_status": r["entry_status"],
                        "first_trade_session": r["first_trade_session"],
                        "first_trade_date": r["first_trade_date"],
                        "active_trade_sessions": r["active_trade_sessions"],
                        "trade_count": r["trade_count"],
                        "vector_rejection_rate": r["vector_rejection_rate"],
                        "mean_exposure": r["mean_exposure"],
                        "effective_n": r["effective_n"],
                        "top1_weight_mean": r["top1_weight_mean"],
                        "sharpe": r["sharpe"],
                        "total_return": r["total_return"],
                    }
                    for r in group_sorted
                },
            },
            "manifests": {str(r["seed"]): r["manifest_path"] for r in group_sorted},
        }
        candidates.append(cand_entry)

    # Deterministic ranking with explicit tie-tolerance rule
    eligible_pool = [c for c in candidates if c["eligible"]]
    ineligible_pool = sorted(
        [c for c in candidates if not c["eligible"]],
        key=lambda c: (c["delta_threshold"], c["threshold_condition_id"]),
    )

    selected: dict[str, Any] | None = None
    selection_reason = "no_eligible_candidate"
    ranked_eligible: list[dict[str, Any]] = []

    if eligible_pool:
        best_sharpe = max(float(c["mean_sharpe"]) for c in eligible_pool)
        top_tied = [
            c for c in eligible_pool if abs(float(c["mean_sharpe"]) - best_sharpe) <= tie_tolerance
        ]
        top_tied.sort(key=lambda c: (c["delta_threshold"], c["threshold_condition_id"]))
        winner = top_tied[0]
        rest = [c for c in eligible_pool if c["threshold_condition_sha256"] != winner["threshold_condition_sha256"]]
        rest.sort(key=lambda c: (-float(c["mean_sharpe"]), c["delta_threshold"], c["threshold_condition_id"]))
        ranked_eligible = [winner, *rest]

        selection_reason = (
            "tie_broken_by_lower_delta_threshold"
            if len(top_tied) > 1
            else "unique_highest_validation_mean_sharpe"
        )
        selected = {
            "threshold_condition_id": winner["threshold_condition_id"],
            "threshold_condition_sha256": winner["threshold_condition_sha256"],
            "threshold_config": winner["threshold_config"],
            "mean_sharpe": winner["mean_sharpe"],
            "std_sharpe": winner["std_sharpe"],
            "mean_total_return": winner["mean_total_return"],
            "mean_vector_rejection_rate": winner["mean_vector_rejection_rate"],
            "mean_exposure": winner["mean_exposure"],
            "closed_loop_summary": winner["closed_loop_summary"],
            "selection_reason": selection_reason,
            "tied_candidate_ids": [c["threshold_condition_id"] for c in top_tied],
        }

    sample = records[0]
    audit_record: dict[str, Any] = {
        "selection_rule_version": rule_version,
        "selection_status": "selected" if selected is not None else "failed",
        "selection_reason": selection_reason,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fold": fold_name or sample.get("dataset_name"),
        "algorithm": algo,
        "split": "validation",
        "required_seeds": required_seeds,
        "tie_tolerance": float(tie_tolerance),
        "closed_loop_constraints": (
            {
                "min_rejection_rate": float(min_rejection_rate),
                "max_rejection_rate": float(max_rejection_rate),
                "min_mean_exposure": float(min_mean_exposure),
                "min_active_sessions": int(min_active_sessions),
            }
            if is_v2_rule
            else None
        ),
        "data_sha256": sample["data_sha256"],
        "environment_code_sha256": json.loads(sample["environment_code_sha256"]),
        "threshold_implementation_sha256": next(iter(impl_hashes)),
        "model_training_run_type": sample["run_type"],
        "model_sha256_by_seed": {str(k): v for k, v in sorted(model_by_seed.items())},
        "unthresholded_validation_baseline": baseline_summary,
        "selected": selected,
        "candidates": [*ranked_eligible, *ineligible_pool],
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, audit_record)
    return audit_record
