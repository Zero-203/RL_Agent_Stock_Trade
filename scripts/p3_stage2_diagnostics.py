"""Audit verified P3 development-fold replays and describe the G2A diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(directory):
    check = read(directory / "p3_checks.json")
    run = read(directory / "run_manifest.json")
    model = read(directory / "model_metadata.json")
    cfg = model["effective_config"]
    if cfg["run_type"] != "pilot":
        return None
    if (run["split"] != "validation" or run["threshold_mode"] != "none"
            or run["status"] != "completed" or model["status"] != "completed"
            or cfg["dataset_name"] not in ("fold_1", "fold_2") or cfg["seed"] != 42
            or cfg["algorithm"] not in ("ppo", "recurrentppo")
            or run["input_sha256"]["data"] != cfg["data_hashes"]["val_csv"]
            or check["model_sha256"] != run["input_sha256"]["model"]
            or check["training_run"] != model["run_id"] or not all(run["checks"].values())):
        raise ValueError(f"Invalid validation replay: {directory}")
    if cfg["algorithm"] == "recurrentppo" and not check.get("lstm_calls_verified"):
        raise ValueError(f"Missing LSTM replay checks: {directory}")
    for name in ("actions.csv", "metrics.json", "holdings.csv", "account_value.csv"):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != run["output_sha256"][name]:
            raise ValueError(f"Changed replay file: {directory / name}")
    accounts = pd.read_csv(directory / "account_value.csv").set_index("date")
    holdings = pd.read_csv(directory / "holdings.csv")
    actions = pd.read_csv(directory / "actions.csv")
    metrics = read(directory / "metrics.json")["strategy"]
    if len(accounts) != check["dates"] or len(actions) != check["fill_rows"]:
        raise ValueError(f"Incomplete trajectory: {directory}")
    weights = holdings.position_value / holdings.date.map(accounts.account_value)
    in_band = weights.between(.02, .05)
    price = holdings.adjusted_mark_price
    env = cfg["environment"]
    mode = env.get("pilot_mode", env["env_version"])
    row = {
        "fold": cfg["dataset_name"], "algorithm": cfg["algorithm"], "seed": cfg["seed"],
        "mode": mode, "lambda": env.get("concentration_lambda", 0),
        "action_notional_ratio": env.get("action_notional_ratio"),
        "learning_rate": cfg["model_kwargs"]["learning_rate"],
        "initial_action_bias": cfg["model_kwargs"].get("initial_action_bias", 0.0),
        "ent_coef": cfg["model_kwargs"]["ent_coef"], "requested": cfg["requested_timesteps"],
        "actual": cfg["actual_timesteps"], "seconds": model["duration_seconds"],
        "concentration_pass": metrics["top1_weight_mean"] < .20
        and (metrics["effective_n"] or 0) >= 10,
        "max_account_difference": check["max_account_difference"],
        "buy_days": actions.loc[actions.executed_shares > 0, "date"].nunique(),
        "sell_days": actions.loc[actions.executed_shares < 0, "date"].nunique(),
        "action_abs_p95": actions.model_action.abs().quantile(.95),
        "model_sha256": check["model_sha256"], "val_sha256": cfg["data_hashes"]["val_csv"],
        "revision": model["runtime"]["git_revision"], "run_id": model["run_id"],
    }
    for key, mask in (("low", price < 5), ("high", price > 100)):
        hits = holdings[in_band & mask]
        row[key + "_band_days"] = hits.date.nunique()
        row[key + "_band_tickers"] = ",".join(sorted(hits.tic.unique()))
    # Separate sub-unit requests from whole-unit orders that never execute.
    high = actions[actions.adjusted_execution_price > 100]
    row["high_positive_actions"] = int((high.model_action > 0).sum())
    row["high_buy_requests"] = int((high.requested_shares > 0).sum())
    row["high_buy_fills"] = int((high.executed_shares > 0).sum())
    for key in ("top1_weight_mean", "top5_weight_mean", "effective_n", "mean_exposure",
                "total_return", "sharpe", "max_drawdown", "gross_turnover", "cumulative_cost"):
        row[key] = metrics[key]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="P3 stage-2 validation output directory")
    args = parser.parse_args()
    rows = [describe(p.parent) for p in sorted(args.root.rglob("p3_checks.json"))]
    frame = pd.DataFrame([row for row in rows if row is not None])
    if frame.empty:
        raise ValueError("No verified pilot replays")
    keys = ["fold", "algorithm", "mode", "lambda", "ent_coef", "action_notional_ratio",
            "learning_rate", "initial_action_bias", "requested"]
    if frame.duplicated(keys).any() or (frame.groupby("fold").val_sha256.nunique() > 1).any():
        raise ValueError("Duplicate conditions or inconsistent validation files")
    frame.sort_values(keys).to_csv(args.root / "pilot_diagnostics.csv", index=False)
    print(f"{len(frame)} verified pilots, {frame.concentration_pass.sum()} meet concentration targets")


if __name__ == "__main__":
    main()
