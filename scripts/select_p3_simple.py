"""Select the frozen v1 threshold or audit one stage-2 validation fold."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

PAIRS = {(algorithm, seed) for algorithm in ("sac", "tqc") for seed in (42, 2024, 2026)}
CANDIDATES = (2, 5, 10)
STAGE2_CANDIDATES = (0.05, 0.10, 0.20)


def select(rows, *, fold=None, pilot=False):
    if pilot and fold not in ("fold_1", "fold_2"):
        raise ValueError("Stage-2 pilots require fold_1 or fold_2")
    candidates = STAGE2_CANDIDATES if fold else CANDIDATES
    key = "a_min" if fold else "q_min"
    pairs = {(algo, 42) for algo in ("sac", "tqc")} if pilot else PAIRS
    groups = {q: {} for q in candidates}
    diagnostics = {q: {} for q in candidates}
    model_hashes = {}
    controls = {}
    condition_ids = {}
    shared = None
    implementation = None
    for row in rows:
        pair = row["algorithm"], int(row["seed"])
        if (
            pair not in pairs
            or row["run_type"] != ("pilot" if pilot else "main")
            or row["split"] != "validation"
        ):
            raise ValueError(
                "Expected matching SAC/TQC validation runs for the registered seeds"
            )
        if fold and (row.get("dataset_name") != fold or
                     json.loads(row["environment"]).get("env_version") != "v2_scale_invariant"):
            raise ValueError("Unexpected stage-2 fold or environment")
        context = tuple(
            row[k]
            for k in (
                "data_sha256",
                "environment",
                "environment_code_sha256",
                "reference_sha256",
                "annualization",
                "risk_free_rate",
            )
        )
        if shared is not None and context != shared:
            raise ValueError("Validation inputs or metric definitions differ")
        shared = context
        if model_hashes.setdefault(pair, row["model_sha256"]) != row["model_sha256"]:
            raise ValueError(f"Model changed for {pair}")
        if row["threshold_mode"] == "none":
            if fold:
                pair_id = f"{pair[0]}:{pair[1]}"
                if pair_id in controls:
                    raise ValueError(f"Duplicate no-threshold control for {pair_id}")
                score = float(row["sharpe"]) if row["sharpe"] else None
                controls[pair_id] = score if score is not None and math.isfinite(score) else None
            continue
        config = json.loads(row["threshold_config"])
        q = config.get(key)
        if fold and config.get("rule") != "notional_ratio_v1":
            raise ValueError("Expected notional_ratio_v1")
        if (
            row["threshold_mode"] != "simple"
            or set(config) != ({"rule", key} if fold else {key})
            or (fold and type(q) is not float)
            or (not fold and type(q) is not int)
            or q not in groups
        ):
            raise ValueError("Unexpected threshold condition")
        digest = row["threshold_implementation_sha256"]
        if not digest or (implementation is not None and implementation != digest):
            raise ValueError("Simple threshold implementation differs across runs")
        implementation = digest
        if (
            condition_ids.setdefault(q, row["threshold_condition_id"])
            != row["threshold_condition_id"]
        ):
            raise ValueError("Inconsistent condition identity")
        if pair in groups[q]:
            raise ValueError(f"Duplicate result for {pair} with {key}={q}")
        if fold:
            rate = float(row["simple_rejection_rate"]) if row["simple_rejection_rate"] else None
            exposure = float(row["mean_exposure"])
            days = int(float(row["active_trade_days"]))
            if rate is not None and not 0 <= rate <= 1:
                raise ValueError("Invalid rejection rate")
            if not math.isfinite(exposure) or exposure < 0 or days < 0:
                raise ValueError("Invalid exposure or trade days")
            diagnostics[q][f"{pair[0]}:{pair[1]}"] = {
                "rejection_rate": rate, "mean_exposure": exposure,
                "active_trade_days": days, "first_trade_date": row["first_trade_date"] or None,
                "nonempty_in_band": days > 0 and exposure > 0 and rate is not None and .05 <= rate <= .85,
                "effective_n": float(row["effective_n"]) if row.get("effective_n") else None,
                "top1_weight_mean": float(row["top1_weight_mean"]) if row.get("top1_weight_mean") else None,
            }
        value = float(row["sharpe"]) if row["sharpe"] else None
        groups[q][pair] = value if value is not None and math.isfinite(value) else None

    records = []
    for q, group in groups.items():
        missing = [
            f"{algo}:{seed}"
            for algo, seed in sorted(pairs)
            if group.get((algo, seed)) is None
        ]
        records.append(
            {
                key: q,
                "threshold_condition_id": condition_ids.get(q),
                "validation_sharpe": {
                    f"{a}:{s}": v for (a, s), v in sorted(group.items())
                },
                "missing_or_invalid": missing,
                "mean_sharpe": None if missing else mean(group.values()),
            }
        )
    if fold:
        # Stage 2 needs joint review of exposure and entry before any freeze.
        for record in records:
            record["diagnostics"] = diagnostics[record[key]]
            record["paired_sharpe_delta"] = {
                pid: score - controls[pid] if score is not None and controls.get(pid) is not None else None
                for pid, score in record["validation_sharpe"].items()
            }
        in_band = {}
        for algo, seed in sorted(pairs):
            pair_id = f"{algo}:{seed}"
            in_band[pair_id] = [
                q for q in candidates
                if diagnostics[q].get(pair_id, {}).get("nonempty_in_band")
            ]
        return {
            "fold": fold, "run_type": "pilot" if pilot else "main",
            "selection_status": "pending_review", "candidates": records,
            "nonempty_candidates_in_band": in_band,
            "control_sharpe": controls,
            "missing_or_invalid_controls": sorted(pid for pid in in_band if controls.get(pid) is None),
            "data_sha256": shared[0] if shared else None,
            "threshold_implementation_sha256": implementation,
            "model_hashes": {f"{a}:{s}": h for (a, s), h in sorted(model_hashes.items())},
        }
    eligible = [r for r in records if r["mean_sharpe"] is not None]
    winner = None
    if eligible:
        best = max(r["mean_sharpe"] for r in eligible)
        winner = min(r["q_min"] for r in eligible if best - r["mean_sharpe"] <= 1e-9)
    return {
        "rule_commit": "9a1c8b3",
        "selection_status": "selected" if winner is not None else "failed",
        "selected_q_min": winner,
        "candidates": records,
        "threshold_implementation_sha256": implementation,
        "model_hashes": {f"{a}:{s}": h for (a, s), h in sorted(model_hashes.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summary", type=Path, help="CSV produced by backtest.py summarize or batch"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", choices=("fold_1", "fold_2", "fold_3", "fold_4"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8-sig", newline="") as file:
        result = select(csv.DictReader(file), fold=args.fold, pilot=args.pilot)
    result["summary_sha256"] = hashlib.sha256(args.summary.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["selection_status"], result.get("selected_q_min", args.fold))


if __name__ == "__main__":
    main()
