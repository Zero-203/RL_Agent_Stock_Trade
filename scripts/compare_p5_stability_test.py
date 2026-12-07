"""Evaluate the recorded exploratory stability decision on the audited test grid."""
import argparse
import csv
import hashlib
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from backtest.data import write_json
from ensemble.audit_runs import audit, verify_hash
from ensemble.selection import ALGORITHMS, SEEDS, read_json, require_fields
from ensemble.stability import identity, select_robust
from ensemble import stability

METRICS = ("sharpe", "total_return", "max_drawdown")


def test_summaries(runs):
    """Describe all four algorithms without choosing a new test winner."""
    summaries = []
    for algorithm in ALGORITHMS:
        group = sorted((r for r in runs if r["threshold_mode"] == "none"
                        and r["algorithm"] == algorithm), key=lambda r: r["seed"])
        if tuple(r["seed"] for r in group) != SEEDS:
            raise ValueError(f"Incomplete test grid for {algorithm}")
        for metric in METRICS:
            values = [r[metric] for r in group]
            summaries.append(dict(algorithm=algorithm, metric=metric,
                                  **{f"seed_{r['seed']}": r[metric] for r in group},
                                  mean=None if None in values else statistics.mean(values),
                                  sd=None if None in values else statistics.stdev(values)))
    return summaries


def compare(decision, report):
    """Use fixed validation identities. A missing metric propagates through its summary."""
    if (report["status"] != "complete" or report["verified_count"] != 24
            or report["market_verification"] != "prices_and_tradability_for_verified_runs"):
        details = "; ".join(report.get("errors", [])[:3])
        raise ValueError(f"Need 24 market-verified runs, received {report['verified_count']}. {details}")
    runs = [row for row in report["runs"] if row["threshold_mode"] == "none"]
    formal, = [row for row in runs if row["selected"]]
    require_fields(decision["formal_model"], identity(formal), "formal model")
    algorithm = decision["robust_algorithm"]
    group = sorted((r for r in runs if r["algorithm"] == algorithm), key=lambda r: r["seed"])
    if [r["seed"] for r in group] != [42, 2024, 2026]:
        raise ValueError("Expected all three no-threshold seeds for the recorded algorithm")
    matches = [r for r in group if identity(r) == identity(decision["robust_model"])]
    if len(matches) != 1:
        raise ValueError("Recorded representative does not match a verified model")
    representative = matches[0]

    def individual(role, run):
        return dict(role=role, **identity(run), manifest_sha256=run["manifest_sha256"],
                    account_path=run["account_path"], **{name: run[name] for name in METRICS})

    rows = [individual("formal", formal)]
    for run in group:
        rows.append(individual("representative" if run is representative else "seed", run))
    for role, statistic in (("seed_mean", statistics.mean), ("seed_sample_sd", statistics.stdev)):
        summary = dict(role=role, algorithm=algorithm)
        for metric in METRICS:
            values = [r[metric] for r in group]
            summary[metric] = statistic(values) if None not in values else None
        rows.append(summary)
    for row in rows:
        for label, reference in (("formal", formal), ("representative", representative)):
            for metric in METRICS:
                left, right = row[metric], reference[metric]
                valid = row["role"] != "seed_sample_sd" and left is not None and right is not None
                row[f"delta_vs_{label}_{metric}"] = left - right if valid else None
    return rows


def load_decision(root):
    folder = root / "final_deliverables/P5"
    decision_bytes = (folder / "stability_v1/decision.json").read_bytes()
    decision = read_json(decision_bytes)
    require_fields(decision, dict(split="validation", formal_selection_changed=False), "study scope")
    verify_hash(Path(stability.__file__), decision["analysis_sha256"])
    verify_hash(folder / "reproduction_v1/validation_audit.json", decision["replay_audit_sha256"])
    record = folder / "selection_v1/selection_record.json"
    verify_hash(record, decision["selection_record_sha256"])
    frozen = read_json(record.read_bytes())
    robust = select_robust(frozen["candidates"])
    require_fields(decision["formal_model"], identity(frozen["selected"]), "formal model")
    require_fields(decision["robust_model"], identity(robust), "validation representative")
    require_fields(decision, {"robust_algorithm": robust["algorithm"]}, "validation algorithm")
    return decision, hashlib.sha256(decision_bytes).hexdigest()


def evaluate(root, inputs, market, output_root):
    decision, digest = load_decision(root)
    return publish(decision, digest, audit(root, inputs, market), output_root)


def publish(decision, digest, report, output_root):
    rows = compare(decision, report)
    now = datetime.now(timezone.utc)
    destination = output_root / (now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    evidence = dict(
        analysis="exploratory", split="test", threshold_mode="none", created_at_utc=now.isoformat(),
        decision_sha256=digest,
        selection_record_sha256=decision["selection_record_sha256"],
        test_data_sha256=report["test_data_sha256"], verified_count=report["verified_count"],
        audited_manifests=[r["manifest_sha256"] for r in report["runs"]],
        interpretation="Seed summaries describe three separate runs. No portfolio is simulated. "
                       "Deltas subtract the named reference in original units. "
                       "An undefined seed value leaves that metric's mean and sample SD undefined.",
        rows=rows, stability=test_summaries(report["runs"]),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_root) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        write_json(stage / "comparison.json", evidence)
        for name, data in (("comparison", rows), ("stability", evidence["stability"])):
            with (stage / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Test directories or run_manifest.json files")
    parser.add_argument("--market", type=Path, required=True, help="Frozen trade_data.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/p5_stability_test")
    args = parser.parse_args()
    try:
        print(evaluate(ROOT, args.inputs, args.market, args.output_root))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, BadZipFile) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
