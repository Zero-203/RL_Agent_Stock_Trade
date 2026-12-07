"""Audit the P3/P4 formal test deliveries against P5 selection v1."""
import argparse
import csv
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLBACKEND", "Agg")

from backtest.data import write_json
from ensemble.audit_runs import audit


def save_report(report, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        rows = report["runs"]
        if rows:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            with (stage / "runs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for row in rows:
                    writer.writerow({
                        key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                        if isinstance(value, (list, dict)) else value
                        for key, value in row.items()
                    })
        if report["status"] == "complete":
            pairs = report["paired_differences"]
            with (stage / "paired_differences.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
                writer.writeheader()
                writer.writerows(pairs)
        write_json(stage / "audit.json", report)
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Exit 0: all 24 strategy runs verified. Exit 2: missing deliveries or usage error. "
        "Exit 1: invalid input or audit failure. Benchmark and baseline curves require separate review."
    ))
    parser.add_argument("inputs", nargs="*", type=Path, help="Formal test directories or run_manifest.json files")
    parser.add_argument("--template", action="store_true", help="Generate an empty 24-row intake list")
    parser.add_argument("--market", type=Path, help="Check prices and tradability against the frozen trade_data.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/p5_test_audit")
    args = parser.parse_args()
    if bool(args.inputs) == args.template:
        parser.error("Supply one or more test inputs, or use --template alone")
    if args.template and args.market:
        parser.error("--market requires test deliveries")

    now = datetime.now(timezone.utc)
    destination = args.output_root / (now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    try:
        report = audit(ROOT, args.inputs, args.market)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, BadZipFile) as error:
        report = dict(status="failed", errors=[f"{type(error).__name__}: {error}"], runs=[])
    report.update(created_at_utc=now.isoformat(), inputs=[str(p.resolve()) for p in args.inputs],
                  template=args.template)
    save_report(report, destination)
    print(f"{report['status']}: {report.get('verified_count', 0)}/24 strategy runs verified")
    if report["runs"]:
        print("Market verification:", report["market_verification"])
        for name, coverage in report["reference_coverage"].items():
            print(f"{name}: {coverage['runs_with_reference']}/24 reported hashes, curves require separate review")
    print(destination)
    for error in report["errors"]:
        print(error, file=sys.stderr)
    return {"complete": 0, "incomplete": 2, "failed": 1}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
