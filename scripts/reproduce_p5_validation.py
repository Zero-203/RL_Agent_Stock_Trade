"""Replay the frozen P5 conditions on validation data and audit both sets of ledgers."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLBACKEND", "Agg")

from backtest.data import sha256, write_json
from ensemble.audit_runs import expected_runs, load_freeze
from ensemble.reconciliation import load_audit_market
from ensemble.replay_comparison import compare
from ensemble.selection import choose, read_json
from ensemble.validation_checks import check_run, verify_archives
from ensemble.validation_replay import run_validation


def plot_scores(rows, selected_hash, path):
    """Show the size and direction of each platform difference at the same scale."""
    import matplotlib.pyplot as plt

    base = sorted((r for r in rows if r["mode"] == "none"),
                  key=lambda r: r["archive_sharpe"], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 5.7), layout="constrained")
    labels = []
    for i, row in enumerate(base):
        old, new = row["archive_sharpe"], row["replay_sharpe"]
        label = f"{row['algorithm'].upper()}  {row['seed']}"
        if row["model_sha256"] == selected_hash:
            label += "  (frozen)"
        labels.append(label)
        if new is not None:
            ax.plot([old, new], [i, i], color="#8595a3", lw=2, zorder=1)
        ax.scatter(old, i, s=66, color="#154d72", label="Archive" if i == 0 else None)
        ax.scatter(new, i, s=24, marker="D", color="#ed9437", label="CPU replay" if i == 0 else None)
    ax.set_yticks(range(len(base)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Annualized validation Sharpe")
    ax.set_title("SSE48   /   No threshold   /   2021–2022", loc="left", pad=15)
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def review(runs, frozen, output):
    rows = compare(ROOT, runs)
    market = load_audit_market(ROOT / "final_deliverables/P4/02_training_data/dataset_splits/val_data.csv")
    models = {(c["algorithm"], c["seed"]): c for c in frozen["candidates"]}
    evidence = []
    for path in sorted(runs.glob("*/run_manifest.json")):
        run = read_json(path.read_bytes())
        metrics = check_run(path.parent, run, models, market)
        evidence.append(dict(
            algorithm=run["algorithm"], seed=run["seed"], mode=run["threshold_mode"],
            manifest_sha256=sha256(path), model_sha256=run["input_sha256"]["model"],
            account_sha256=run["output_sha256"]["account_value.csv"],
            actions_sha256=run["output_sha256"]["actions.csv"], runtime=run["runtime"],
            metrics=metrics,
        ))
    archives = verify_archives(ROOT, frozen["candidates"], market)
    scores = [dict(algorithm=r["algorithm"], seed=r["seed"], sharpe=r["replay_sharpe"],
                   model_sha256=r["model_sha256"]) for r in rows if r["mode"] == "none"]
    # A replay with an undefined score is still evidence. Keep it in the comparison.
    winner = choose(scores) if all(r["sharpe"] is not None for r in scores) else None
    plot_scores(rows, frozen["selected"]["model_sha256"], output / "validation_sharpe.png")
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    record = dict(
        split="validation", checked_at_utc=datetime.now(timezone.utc).isoformat(),
        audit_platform=platform.platform(), audit_machine=platform.machine(),
        frozen_at_utc=frozen["frozen_at_utc"], frozen_model_sha256=frozen["selected"]["model_sha256"],
        selection_record_sha256=sha256(ROOT / "final_deliverables/P5/selection_v1/selection_record.json"),
        comparison_sha256=sha256(output / "comparison.csv"),
        archive_checks=archives, replay_count=len(rows), diagnoses=dict(Counter(r["diagnosis"] for r in rows)),
        replay_top_candidate=winner, replay_runs=evidence,
    )
    write_json(output / "validation_audit.json", record)
    print("Validation comparison:", record["diagnoses"])
    print("Replay ranking:", winner)
    print("Evidence:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Audit an existing directory of 24 validation runs")
    args = parser.parse_args()
    frozen = load_freeze(ROOT)
    conditions = expected_runs(ROOT, frozen)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = ROOT / "results/p5_validation" / run_id
    output.mkdir(parents=True)
    print("Working directory:", output, flush=True)
    runs = args.runs or run_validation(ROOT, output, frozen["candidates"], conditions.values())
    review(runs, frozen, output)


if __name__ == "__main__":
    main()
