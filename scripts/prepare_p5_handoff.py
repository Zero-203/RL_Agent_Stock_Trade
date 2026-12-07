"""Prepare one auditable P5 handoff after the formal strategy and reference deliveries arrive."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4
from zipfile import BadZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from audit_p5_test import save_report
from compare_p5_stability_test import load_decision, publish
from backtest.data import sha256, write_json
from ensemble.audit_runs import audit
from ensemble.reference_audit import check_strategy_references, verify_references


def prepare(root, inputs, market, index, baseline, output):
    decision, digest = load_decision(root)
    report = audit(root, inputs, market)
    if report["status"] != "complete":
        raise ValueError(f"Strategy audit {report['status']} ({report['verified_count']}/24). "
                         f"Run audit_p5_test.py for details. {report['errors'][:2]}")
    refs, curves = verify_references(root, "test", market, index, baseline)
    refs["embedded_metric_counts"] = check_strategy_references(report, curves, baseline, index)
    selected, = [r for r in report["runs"] if r["selected"]]
    account = Path(selected["account_path"])
    curves.insert(1, "formal", pd.read_csv(account).nav)
    now = datetime.now(timezone.utc)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / (now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "handoff"
        save_report(report, stage / "strategies")
        supplemental = publish(decision, digest, report, stage)
        supplemental.rename(stage / "exploratory")
        shutil.copyfile(account, stage / "formal_account.csv")
        curves.to_csv(stage / "formal_vs_references.csv", index=False)
        write_json(stage / "references.json", refs)
        summary = [{"series": name, **{k: row[k] for k in ("total_return", "max_drawdown", "sharpe")}}
                   for name, row in (("formal", selected), *refs["metrics"].items())]
        pd.DataFrame(summary).to_csv(stage / "formal_metrics.csv", index=False)
        write_json(stage / "handoff.json", dict(
            status="automated_checks_passed_pending_human_review", created_at_utc=now.isoformat(),
            formal_model=decision["formal_model"], formal_manifest_sha256=selected["manifest_sha256"],
            selection_record_sha256=decision["selection_record_sha256"], decision_sha256=digest,
            interpretation="Formal reuses one of 24 runs. Exploratory results are separate. "
                           "References were independently aligned. See references.json for embedded coverage. "
                           "P2 sign-off, exception review and P6 receipt must be recorded separately.",
            sha256={p.relative_to(stage).as_posix(): sha256(p) for p in sorted(stage.rglob("*")) if p.is_file()},
        ))
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Formal strategy folders or run manifests only")
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Equal-weight test run directory")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/p5_handoff")
    args = parser.parse_args()
    try:
        print(prepare(ROOT, args.inputs, args.market, args.index, args.baseline, args.output_root))
    except (ValueError, OSError, KeyError, TypeError, AssertionError, BadZipFile) as exc:
        parser.exit(1, f"No handoff published: {exc}\n")


if __name__ == "__main__":
    main()
