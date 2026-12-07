"""Run the exploratory P5 stability study using validation records only."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
from uuid import uuid4
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ.setdefault("MPLBACKEND", "Agg")

from backtest.data import sha256, write_json
from ensemble.audit_runs import load_freeze, verify_hash
from ensemble.selection import PACKAGE, check_text_hash, read_json
from ensemble.stability import grid, held_out_seeds, identity, select_robust, sensitivity, summarize


def archive_rows(root, candidates):
    rows = []
    with ZipFile(root / PACKAGE) as package:
        for c in candidates:
            path, sep, member = c["validation_path"].partition("!")
            if sep and path != PACKAGE:
                raise ValueError("Unexpected validation package")
            raw = (package.read(member + "/metrics.json") if sep
                   else (root / path / "metrics.json").read_bytes())
            check_text_hash(raw, c["metrics_sha256"], path)
            rows.append({**c, **read_json(raw)["strategy"]})
    return rows


def replay_rows(audit, candidates):
    if audit["split"] != "validation":
        raise ValueError("Expected validation replay")
    original = grid(candidates)
    rows = []
    for run in audit["replay_runs"]:
        if run["mode"] != "none":
            continue
        key = run["algorithm"], run["seed"]
        if key not in original or identity(original[key]) != identity(run):
            raise ValueError(f"Replay identity mismatch: {key}")
        rows.append({**original[key], **run["metrics"]})
    grid(rows)
    return rows


def tables(archive, replay):
    output = {"models": [], "stability": [], "sensitivity": [], "held_out_seeds": []}
    for source, candidates in (("archive", archive), ("replay", replay)):
        data = grid(candidates)
        rows = summarize(data)
        for c in candidates:
            output["models"].append(dict(source=source, **identity(c), sharpe=c["sharpe"],
                                         total_return=c["total_return"], max_drawdown=c["max_drawdown"]))
        for name, values in (("stability", rows), ("sensitivity", sensitivity(rows)),
                             ("held_out_seeds", held_out_seeds(data))):
            output[name].extend(dict(source=source, **r) for r in values)
    return output


def run(root, destination):
    from ensemble.stability_plot import plot

    if destination.exists():
        raise FileExistsError(f"Preserving existing study: {destination}")
    frozen = load_freeze(root)
    base = root / "final_deliverables/P5"
    record = base / "selection_v1/selection_record.json"
    replay_path = base / "reproduction_v1/validation_audit.json"
    audit = read_json(replay_path.read_bytes())
    verify_hash(record, audit["selection_record_sha256"])
    archive = archive_rows(root, frozen["candidates"])
    replay = replay_rows(audit, archive)
    robust = select_robust(archive)
    results = tables(archive, replay)
    decision = dict(
        study="exploratory_validation_after_observing_scores", split="validation",
        created_at_utc=datetime.now(timezone.utc).isoformat(), formal_selection_changed=False,
        selection_record_sha256=audit["selection_record_sha256"], replay_audit_sha256=sha256(replay_path),
        analysis_sha256=sha256(root / "src/ensemble/stability.py"),
        formal_model=identity(frozen["selected"]), robust_algorithm=robust["algorithm"],
        robust_model=robust, replay_sensitivity_model=select_robust(replay),
        rule="Maximize mean validation Sharpe minus sample SD across all three seeds. "
             "Use the median-Sharpe seed as the representative. Archive only.",
        test_plan="Report all three robust seeds and their mean and sample SD, plus the fixed "
                  "representative versus the formal model. Reuse existing unfiltered test runs.",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "study"
        stage.mkdir()
        for name, rows in results.items():
            with (stage / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        plot(results["stability"], stage / "stability.png")
        write_json(stage / "decision.json", decision)
        stage.rename(destination)
    print("Formal:", decision["formal_model"])
    print("Exploratory:", robust)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Create stability_v1 once, without overwriting")
    args = parser.parse_args()
    destination = (ROOT / "final_deliverables/P5/stability_v1" if args.publish
                   else ROOT / "results/p5_stability" / uuid4().hex)
    run(ROOT, destination)
