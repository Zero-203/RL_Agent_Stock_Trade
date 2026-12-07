"""Read-only checks for the P5 validation delivery. No test input or human sign-off."""
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from analyze_p5_stability import archive_rows, replay_rows, tables
from compare_p5_stability_test import load_decision
from ensemble.audit_runs import expected_runs, load_freeze, verify_hash
from ensemble.reference_audit import verify_references
from ensemble.selection import PACKAGE, read_json


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def independent_scores(root, frozen):
    """Compute Sharpe directly from archived account values without project metric code."""
    scores = []
    with ZipFile(root / PACKAGE) as package:
        for c in frozen["candidates"]:
            path, sep, member = c["validation_path"].partition("!")
            raw = (package.read(member + "/account_value.csv") if sep
                   else (root / path / "account_value.csv").read_bytes())
            rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            account = [float(row["account_value"]) for row in rows]
            if len(account) != 485 or any(not math.isfinite(v) or v <= 0 for v in account):
                raise ValueError("Invalid validation curve")
            returns = [b/a - 1 for a, b in zip(account, account[1:])]
            score = mean(returns) * math.sqrt(252) / stdev(returns)
            if not math.isclose(score, c["sharpe"], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Independent Sharpe mismatch: {path}")
            scores.append(dict(algorithm=c["algorithm"], seed=c["seed"], sharpe=score,
                               difference=score-c["sharpe"], model_sha256=c["model_sha256"]))
    scores.sort(key=lambda r: -r["sharpe"])
    if scores[0]["sharpe"] - scores[1]["sharpe"] <= 1e-9:
        raise ValueError("Expected the unique v1 winner. Review the tie rule separately.")
    if scores[0]["model_sha256"] != frozen["selected"]["model_sha256"]:
        raise ValueError("Independent winner mismatch")
    return scores


def verify(root):
    base = root / "final_deliverables/P5"
    frozen = load_freeze(root)
    scores = independent_scores(root, frozen)
    decision, digest = load_decision(root)
    replay = base / "reproduction_v1"
    evidence = read_json((replay / "validation_audit.json").read_bytes())
    verify_hash(replay / "comparison.csv", evidence["comparison_sha256"])
    expected = expected_runs(root, frozen)
    for name, rows, mode in (
        ("intake", csv_rows(base / "test_intake_v1/expected_runs.csv"), "threshold_mode"),
        ("comparison", csv_rows(replay / "comparison.csv"), "mode"),
        ("replay", evidence["replay_runs"], "mode"),
    ):
        seen = set()
        for row in rows:
            key = row["algorithm"], int(row["seed"]), row[mode]
            if key in seen or key not in expected or row["model_sha256"] != expected[key]["model_sha256"]:
                raise ValueError(f"Invalid {name} row: {key}")
            if name == "intake":
                spec = expected[key]
                if (row["condition"] != spec["condition"] or row["selected"] != str(spec["selected"])
                        or json.loads(row["threshold_config"]) != spec["threshold_config"]):
                    raise ValueError(f"Intake condition mismatch: {key}")
            seen.add(key)
        if seen != set(expected):
            raise ValueError(f"Incomplete {name}")
    archived = archive_rows(root, frozen["candidates"])
    for name, rows in tables(archived, replay_rows(evidence, archived)).items():
        published = csv_rows(base / "stability_v1" / (name + ".csv"))
        if len(published) != len(rows):
            raise ValueError(f"Wrong row count: {name}")
        for actual, expected_row in zip(published, rows):
            if set(actual) != set(expected_row):
                raise ValueError(f"Wrong columns: {name}")
            for key, value in expected_row.items():
                if isinstance(value, float):
                    matches = math.isclose(float(actual[key]), value, abs_tol=1e-12, rel_tol=1e-12)
                else:
                    matches = actual[key] == str(value)
                if not matches:
                    raise ValueError(f"Published {name} mismatch: {key}")
    p4 = root / "final_deliverables/P4"
    data = p4 / "02_training_data/dataset_splits"
    refs, _ = verify_references(root, "validation", data / "val_data.csv", data / "val_index.csv",
                                p4 / "03_backtest_data/equal_weight_baseline")
    return dict(scope="P5 automated validation checks only. Independent reviewer sign-off remains separate.",
                selection_record_sha256=decision["selection_record_sha256"], decision_sha256=digest,
                formal=decision["formal_model"], exploratory=decision["robust_model"],
                expected_conditions=len(expected), scores=scores, references=refs)


if __name__ == "__main__":
    print(json.dumps(verify(ROOT), indent=2, allow_nan=False))
