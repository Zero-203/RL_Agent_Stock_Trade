"""Apply the frozen joint simple-threshold rule to a unified validation summary."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

PAIRS = {(algorithm, seed) for algorithm in ("sac", "tqc") for seed in (42, 2024, 2026)}
CANDIDATES = (2, 5, 10)


def select(rows):
    groups = {q: {} for q in CANDIDATES}
    model_hashes = {}
    condition_ids = {}
    shared = None
    implementation = None
    for row in rows:
        pair = row["algorithm"], int(row["seed"])
        if (
            pair not in PAIRS
            or row["run_type"] != "main"
            or row["split"] != "validation"
        ):
            raise ValueError(
                "Expected only formal SAC/TQC validation runs for the registered seeds"
            )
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
            continue
        config = json.loads(row["threshold_config"])
        q = config.get("q_min")
        if (
            row["threshold_mode"] != "simple"
            or set(config) != {"q_min"}
            or type(q) is not int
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
            raise ValueError(f"Duplicate result for {pair} with q_min={q}")
        value = float(row["sharpe"]) if row["sharpe"] else None
        groups[q][pair] = value if value is not None and math.isfinite(value) else None

    records = []
    for q, group in groups.items():
        missing = [
            f"{algo}:{seed}"
            for algo, seed in sorted(PAIRS)
            if group.get((algo, seed)) is None
        ]
        records.append(
            {
                "q_min": q,
                "threshold_condition_id": condition_ids.get(q),
                "validation_sharpe": {
                    f"{a}:{s}": v for (a, s), v in sorted(group.items())
                },
                "missing_or_invalid": missing,
                "mean_sharpe": None if missing else mean(group.values()),
            }
        )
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
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8-sig", newline="") as file:
        result = select(csv.DictReader(file))
    result["summary_sha256"] = hashlib.sha256(args.summary.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["selection_status"], result["selected_q_min"])


if __name__ == "__main__":
    main()
