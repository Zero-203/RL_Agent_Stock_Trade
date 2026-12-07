"""Run the P5 validation selection. Only --freeze publishes a frozen record."""
import argparse
import csv
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backtest.data import sha256, write_json
from ensemble.selection import PROTOCOL, evaluate


def publish(record, destination):
    """Publish a complete directory at once. A previous freeze must be preserved."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Selection already exists: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "record"
        stage.mkdir()
        rows = record.get("candidates", [])
        if rows:
            with (stage / "validation_candidates.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                for candidate in rows:
                    row = dict(candidate)
                    row["environment_code_sha256"] = json.dumps(row["environment_code_sha256"], sort_keys=True)
                    writer.writerow(row)
        if record["status"] == "frozen":
            write_json(stage / "selected_model.json", {
                **record["selected"], "status": "frozen", "frozen_at_utc": record["frozen_at_utc"],
                "protocol": record["protocol"], "protocol_sha256": record["protocol_sha256"],
                "reason": record["reason"],
            })
        write_json(stage / "selection_record.json", record)
        stage.rename(destination)


def run(root, freeze=False):
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    local = root / "results/ensemble" / run_id
    record = dict(protocol=PROTOCOL, started_at_utc=now.isoformat(), requested_freeze=freeze)
    try:
        result = evaluate(root)
        record.update(result)
        record["selection_code_sha256"] = sha256(root / "src/ensemble/selection.py")
        record["metrics_code_sha256"] = sha256(root / "src/backtest/metrics.py")
        record["status"] = "frozen" if freeze else "preview"
        destination = local
        if freeze:
            destination = root / "final_deliverables/P5/selection_v1"
            record["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        publish(record, destination)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, BadZipFile) as error:
        failure = dict(status="failed", protocol=PROTOCOL, started_at_utc=now.isoformat(),
                       requested_freeze=freeze, selected=None, error=f"{type(error).__name__}: {error}")
        publish(failure, local)
        raise ValueError(f"{failure['error']} (record: {local})") from error
    return destination, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Publish the one-time P5 selection_v1 record")
    args = parser.parse_args()
    try:
        destination, record = run(ROOT, freeze=args.freeze)
    except (OSError, ValueError) as error:
        print(f"Selection failed: {error}", file=sys.stderr)
        return 1
    selected = record["selected"]
    print(f"{record['status']}: {selected['algorithm']} seed={selected['seed']} Sharpe={selected['sharpe']}")
    print(f"SHA256: {selected['model_sha256']}")
    print(f"Output: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
