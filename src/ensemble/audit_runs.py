"""Check the 24 formal test runs against the frozen P5 choice and archived models."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

from backtest.data import sha256
from ensemble.reconciliation import load_audit_market, reconcile
from ensemble.selection import PROTOCOL, evaluate, read_json, require_fields

CORE_FILES = {"account_value.csv", "actions.csv", "holdings.csv", "trades.csv", "metrics.json"}
CONDITIONS = {
    "ppo": {"none": "P0"},
    "recurrentppo": {"none": "P1"},
    "sac": {"none": "S0", "simple": "S1", "critic": "S2"},
    "tqc": {"none": "T0", "simple": "T1", "critic": "T2"},
}


def timestamp(value):
    instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if instant.utcoffset() is None:
        raise ValueError(f"Time zone missing: {value}")
    return instant


def verify_hash(path, expected):
    """Accept only byte matches or Git LF/CRLF conversions of known text formats."""
    if sha256(path) == expected:
        return
    if path.suffix in {".csv", ".json", ".md", ".py"}:
        lf = path.read_bytes().replace(b"\r\n", b"\n")
        for data in (lf, lf.replace(b"\n", b"\r\n")):
            if hashlib.sha256(data).hexdigest() == expected:
                return
    raise ValueError(f"SHA256 mismatch: {path}")


def load_freeze(root: Path):
    """Cross-check both frozen JSON files against the original validation archives."""
    folder = root / "final_deliverables/P5/selection_v1"
    frozen = read_json((folder / "selection_record.json").read_bytes())
    selected = read_json((folder / "selected_model.json").read_bytes())
    require_fields(frozen, {"status": "frozen", "protocol": PROTOCOL}, "selection_record")
    timestamp(frozen["frozen_at_utc"])
    require_fields(selected, frozen["selected"], "selected_model")
    for field in ("status", "frozen_at_utc", "protocol", "protocol_sha256", "reason"):
        if selected[field] != frozen[field]:
            raise ValueError(f"Frozen records disagree on {field}")
    for name, field in (
        (PROTOCOL, "protocol_sha256"),
        ("src/ensemble/selection.py", "selection_code_sha256"),
        ("src/backtest/metrics.py", "metrics_code_sha256"),
    ):
        verify_hash(root / name, frozen[field])

    replay = evaluate(root)
    for field in ("candidate_table_sha256", "metric", "maximum_sharpe", "tie_tolerance",
                  "algorithm_order", "seed_order", "reason"):
        if frozen[field] != replay[field]:
            raise ValueError(f"Frozen selection differs from validation archives: {field}")
    if len(frozen["candidates"]) != len(replay["candidates"]):
        raise ValueError("Incomplete frozen candidate table")
    for candidate, source in zip(frozen["candidates"], replay["candidates"]):
        # Recalculation can differ in the last bit and Git may translate P4 manifest newlines.
        expected = dict(source)
        recomputed = expected.pop("recomputed_sharpe")
        manifest_hash = expected.pop("manifest_sha256")
        require_fields(candidate, expected, "frozen candidate")
        if not math.isclose(candidate["recomputed_sharpe"], recomputed, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Frozen verification Sharpe differs from recalculation")
        if candidate["manifest_sha256"] != manifest_hash:
            if "!" in source["validation_path"]:
                raise ValueError("P3 validation manifest hash mismatch")
            verify_hash(root / source["validation_path"] / "run_manifest.json", candidate["manifest_sha256"])
        if source["selected"] and candidate != frozen["selected"]:
            raise ValueError("Frozen winner differs from the validated selection")
    # The exported CSV is distributed independently to the experiment owners.
    # Verify the displayed choices and scores too, allowing Git line endings.
    expected_rows = []
    for candidate in frozen["candidates"]:
        row = {k: str(v) for k, v in candidate.items()}
        row["environment_code_sha256"] = json.dumps(candidate["environment_code_sha256"], sort_keys=True)
        expected_rows.append(row)
    with (folder / "validation_candidates.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(expected_rows[0]) or list(reader) != expected_rows:
            raise ValueError("Frozen validation_candidates.csv disagrees with selection_record.json")
    return frozen


def expected_runs(root: Path, freeze: dict):
    simple = read_json((root / "config/simple_threshold_frozen_sse48.json").read_bytes())
    if simple != {"q_min": 10}:
        raise ValueError("Simple threshold differs from the frozen v1 handoff")
    archive = root / "final_deliverables/P4/03_backtest_data/formal_validation"
    configs = {}
    for algorithm, summary in (("sac", "min_q"), ("tqc", "truncated_quantile_mean")):
        record = read_json((archive / f"{algorithm}_selection_record.json").read_bytes())
        require_fields(record, dict(algorithm=algorithm, selection_status="selected", split="validation"), algorithm)
        critic = record["selected"]["threshold_config"]
        if critic != dict(rule="critic_delta_v1", summary=summary, delta_threshold=0.0):
            raise ValueError(f"{algorithm}: Critic threshold differs from the frozen v1 handoff")
        configs[algorithm] = critic

    rows = {}
    for candidate in freeze["candidates"]:
        algorithm, seed = candidate["algorithm"], candidate["seed"]
        for mode, condition in CONDITIONS[algorithm].items():
            config = {}
            if mode == "simple":
                config = simple
            elif mode == "critic":
                config = configs[algorithm]
            rows[algorithm, seed, mode] = dict(
                condition=condition, algorithm=algorithm, seed=seed, threshold_mode=mode,
                threshold_config=config, model_sha256=candidate["model_sha256"],
                selected=candidate["selected"] and mode == "none",
            )
    return dict(sorted(rows.items(), key=lambda item: (item[1]["condition"], item[1]["seed"])))


def verify_threshold(manifest, expected):
    from backtest.runner import threshold_identity, threshold_source_files

    # Verify against the integrated runner, not the historical pre-merge P4 condition ID.
    source_hashes = manifest["threshold_code_sha256"]
    digest = hashlib.sha256()
    names = []
    for path in threshold_source_files():
        name = f"{path.parent.name}/{path.name}"
        names.append(name)
        verify_hash(path, source_hashes[name])
        digest.update(f"{name}:{source_hashes[name]}\n".encode())
    if set(source_hashes) != set(names):
        raise ValueError("Unexpected threshold source files")
    framework = manifest["framework_code_sha256"]
    require_fields(framework, {"runner.py": source_hashes["backtest/runner.py"]}, "runner")
    framework_files = list((Path(__file__).resolve().parents[1] / "backtest").glob("*.py"))
    if set(framework) != {p.name for p in framework_files}:
        raise ValueError("Unexpected backtest framework source files")
    for path in framework_files:
        verify_hash(path, framework[path.name])
    require_fields(manifest, {"threshold_config": expected["threshold_config"]}, "frozen threshold")
    identity = threshold_identity(expected["threshold_mode"], manifest["threshold_config"], digest.hexdigest())
    require_fields(manifest, identity, "threshold identity")


def verify_outputs(folder, hashes):
    missing = CORE_FILES.difference(hashes)
    if missing:
        raise ValueError(f"Missing required output hashes: {sorted(missing)}")
    absent = []
    for name, digest in hashes.items():
        if Path(name).name != name or "\\" in name:
            raise ValueError(f"Invalid output name: {name}")
        path = folder / name
        if name not in CORE_FILES and not path.exists():
            absent.append(name)
            continue
        verify_hash(path, digest)
    return sorted(absent)


def verify_run(path, manifest, expected, freeze, universe, environment, market):
    split = universe["splits"]["test"]
    require_fields(manifest, dict(
        status="completed", split="test", model_training_run_type="main", deterministic=True,
        ordered_tickers=universe["ordered_tickers"], environment=environment,
        environment_code_sha256=freeze["selected"]["environment_code_sha256"],
        annualization=252, risk_free_rate=0, price_basis=environment["price_basis"],
        dates=dict(start=split["start"], end=split["end"], observations=split["sessions"]),
    ), "test manifest")
    start = timestamp(manifest["started_at_utc"])
    if start < timestamp(freeze["frozen_at_utc"]):
        raise ValueError("Test started before P5 freeze")
    if timestamp(manifest["completed_at_utc"]) < start:
        raise ValueError("Completion predates start")
    require_fields(manifest["checks"], dict(
        all_dates_replayed=True, model_and_data_unchanged=True, cash_fee_reward_reconciliation=True,
        masks_enforced_when_configured=True,
    ), "runner checks")
    inputs = manifest["input_sha256"]
    if any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
           for value in inputs.values()):
        raise ValueError("Invalid input SHA256")
    hashes = universe["csv_sha256"]
    require_fields(inputs, dict(model=expected["model_sha256"], data=hashes[split["data_file"]]), "test inputs")
    if "market_index" in inputs and inputs["market_index"] != hashes[split["index_file"]]:
        raise ValueError("Wrong test index SHA256")
    verify_threshold(manifest, expected)
    absent = verify_outputs(path.parent, manifest["output_sha256"])
    metrics = reconcile(path.parent, manifest, market=market)
    account = path.parent / "account_value.csv"
    with account.open(encoding="utf-8-sig", newline="") as stream:
        dates = [row["date"] for row in csv.DictReader(stream)]
    if len(dates) != split["sessions"] or dates[0] != split["start"] or dates[-1] != split["end"]:
        raise ValueError("Unexpected account date range")
    return dict(
        **metrics, account_path=str(account), manifest_sha256=sha256(path),
        started_at_utc=manifest["started_at_utc"], condition_id=manifest["threshold_condition_id"],
        runtime=manifest.get("runtime"),
        calendar_sha256=hashlib.sha256("\n".join(dates).encode()).hexdigest(),
        references={k: v for k, v in inputs.items() if k not in ("model", "data")},
        missing_optional_outputs=absent,
    )


def paired_differences(rows):
    """Subtract the reference from the comparison in original units, preserving nulls."""
    metrics = (
        "final_value", "total_return", "annual_return", "annual_volatility", "max_drawdown",
        "sharpe", "trade_count", "cumulative_cost", "gross_turnover", "mean_gross_exposure",
        "threshold_asset_rejection_rate", "threshold_vector_rejection_rate",
    )
    pairs = []
    for algorithm, seed, mode in rows:
        if algorithm not in ("sac", "tqc") or mode != "none":
            continue
        for left, right in (("simple", "none"), ("critic", "none"), ("critic", "simple")):
            comparison = rows[algorithm, seed, left]
            reference = rows[algorithm, seed, right]
            pair = dict(
                algorithm=algorithm, seed=seed, model_sha256=comparison["model_sha256"],
                comparison=f"{left}-{right}", left_condition=comparison["condition"],
                right_condition=reference["condition"],
                runtime_versions_match=(comparison["runtime"] == reference["runtime"]
                                        if comparison.get("runtime") and reference.get("runtime") else None),
            )
            for name in metrics:
                a, b = comparison[name], reference[name]
                pair[f"delta_{name}"] = None if a is None or b is None else a - b
            pairs.append(pair)
    return pairs


def audit(root, inputs, market_path=None):
    freeze = load_freeze(root)
    universe = read_json((root / "config/sse48_baostock_v2_universe.json").read_bytes())
    return audit_deliveries(root, inputs, freeze, universe, market_path)


def audit_deliveries(root, inputs, freeze, universe, market_path=None):
    market = None
    if market_path is not None:
        test_hash = universe["csv_sha256"][universe["splits"]["test"]["data_file"]]
        verify_hash(market_path, test_hash)
        market = load_audit_market(market_path)
    environment = read_json((root / "config/train_model_p4_sac_tqc.json").read_bytes())["environment"]
    rows = expected_runs(root, freeze)
    for row in rows.values():
        row.update(status="missing", manifests=[])
    errors = []
    paths = set()
    for source in inputs:
        if source.is_dir():
            paths.update(p.resolve() for p in source.rglob("run_manifest.json"))
        elif source.is_file() and source.name == "run_manifest.json":
            paths.add(source.resolve())
        else:
            errors.append(f"Expected test directory or run_manifest.json: {source}")

    found = {}
    for path in sorted(paths):
        try:
            manifest = read_json(path.read_bytes())
            key = manifest["algorithm"], manifest["seed"], manifest["threshold_mode"]
            if key not in rows:
                raise ValueError(f"Unexpected condition: {key}")
            rows[key]["manifests"].append(str(path))
            found[key] = manifest
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{path}: {error}")

    for key, manifest in found.items():
        row = rows[key]
        if len(row["manifests"]) > 1:
            row["status"] = "duplicate"
            errors.append(f"Duplicate condition {key}: {row['manifests']}")
            continue
        path = Path(row["manifests"][0])
        try:
            details = verify_run(path, manifest, row, freeze, universe, environment, market)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
            row.update(status="invalid", error=str(error))
            errors.append(f"{path}: {error}")
            continue
        row.update(details, status="verified")

    verified = [row for row in rows.values() if row["status"] == "verified"]
    if len({r["calendar_sha256"] for r in verified}) > 1:
        errors.append("Test calendars differ across runs")
    reference_coverage = {}
    for name in ("market_index", "baseline_equal_weight"):
        recorded = [r["references"][name] for r in verified if name in r["references"]]
        reference_coverage[name] = dict(
            runs_with_reference=len(recorded), missing_or_unverified=len(rows) - len(recorded),
            distinct_hashes=sorted(set(recorded)), curves_reviewed=False,
        )
    selected = next((r for r in verified if r["selected"]), None)
    status = "complete" if len(verified) == len(rows) else "incomplete"
    if errors:
        status = "failed"
    return dict(
        status=status, frozen_at_utc=freeze["frozen_at_utc"], expected_count=len(rows),
        scope="Formal strategy ledgers and frozen identities. Benchmark and baseline curves require separate review.",
        test_data_sha256=universe["csv_sha256"][universe["splits"]["test"]["data_file"]],
        market_verification="prices_and_tradability_for_verified_runs" if market is not None else "manifest_hash_only",
        market_path=str(market_path.resolve()) if market_path is not None else None,
        reference_coverage=reference_coverage,
        verified_count=len(verified), missing_count=sum(r["status"] == "missing" for r in rows.values()),
        selected_test_account=selected["account_path"] if selected else None,
        paired_differences=paired_differences(rows) if status == "complete" else [],
        errors=errors, runs=list(rows.values()),
    )
