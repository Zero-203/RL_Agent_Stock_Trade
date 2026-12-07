"""P5 fixed selection from the archived validation runs, without loading model weights."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from backtest.data import read_metadata, sha256
from backtest.metrics import curve_metrics

ALGORITHMS = ("ppo", "recurrentppo", "sac", "tqc")
SEEDS = (42, 2024, 2026)
TOLERANCE = 1e-9
PROTOCOL = "docs/contracts/contract_p5_selection_v1.md"
PACKAGE = "final_deliverables/P3/P3_validation_handoff.zip"
TABLE = "P5_validation_candidates.csv"


def choose(candidates):
    """Require the complete grid and resolve ties relative to the global maximum."""
    expected = {(a, s) for a in ALGORITHMS for s in SEEDS}
    for candidate in candidates:
        key = candidate["algorithm"], candidate["seed"]
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected candidate: {key}")
        expected.remove(key)
        score = candidate["sharpe"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"Invalid validation Sharpe: {key}")
    if expected:
        raise ValueError(f"Missing candidates: {sorted(expected)}")

    best = max(c["sharpe"] for c in candidates)
    tied = [c for c in candidates if best - c["sharpe"] <= TOLERANCE]
    return min(tied, key=lambda c: (ALGORITHMS.index(c["algorithm"]), c["seed"]))


def check_text_hash(data, expected, name):
    """Allow Git text checkouts to reproduce the archived CRLF bytes."""
    if hashlib.sha256(data).hexdigest() == expected:
        return
    restored = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(restored).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {name}")


def read_json(data):
    return json.loads(data.decode("utf-8-sig"))


def require_fields(actual, expected, source):
    if not isinstance(actual, dict):
        raise ValueError(f"{source}: expected an object")
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"{source}: unexpected or missing {field}")


def read_candidate(root, package, hashes, row):
    """Resolve only the two published archive layouts, including P4's historical URLs."""
    algorithm, seed = row["algorithm"], int(row["seed"])
    if algorithm not in ALGORITHMS or seed not in SEEDS:
        raise ValueError(f"Unexpected model: {algorithm}/{seed}")
    tag = f"{algorithm}_s{seed}"
    owner = "P3" if algorithm in ("ppo", "recurrentppo") else "P4"
    require_fields(row, dict(owner=owner, split="validation", threshold_mode="none"), tag)
    source = row["model_source"]
    names = ("run_manifest.json", "account_value.csv", "metrics.json")
    if owner == "P3":
        if source != f"P3/{tag}/model/{Path(source).name}" or not source.endswith(".zip"):
            raise ValueError(f"{tag}: invalid P3 model path")
        model = package.read(source)
        if hashlib.sha256(model).hexdigest() != hashes[source]:
            raise ValueError(f"{tag}: P3 model checksum mismatch")
        folder = f"P3/{tag}/validation"
        files = {}
        for name in names:
            member = f"{folder}/{name}"
            files[name] = package.read(member)
            if hashlib.sha256(files[name]).hexdigest() != hashes[member]:
                raise ValueError(f"P3 checksum mismatch: {member}")
        return model, f"{PACKAGE}!{source}", f"{PACKAGE}!{folder}", files

    base = root / "final_deliverables/P4"
    model_path = base / "01_trained_models" / algorithm / Path(source).name
    if not model_path.name.startswith(tag + "_") or model_path.suffix != ".zip":
        raise ValueError(f"{tag}: invalid P4 model path")
    runs = list((base / "03_backtest_data/formal_validation").glob(f"{tag}_validation_none-*"))
    if len(runs) != 1:
        raise ValueError(f"{tag}: expected one P4 validation run, found {len(runs)}")
    files = {name: (runs[0] / name).read_bytes() for name in names}
    return (model_path.read_bytes(), model_path.relative_to(root).as_posix(),
            runs[0].relative_to(root).as_posix(), files)


def verify_candidate(row, model, model_path, run_path, files, universe, environment, dates):
    algorithm, seed = row["algorithm"], int(row["seed"])
    tag = f"{algorithm}/{seed}"
    model_hash = hashlib.sha256(model).hexdigest()
    val_hash = universe["csv_sha256"]["val_data.csv"]
    require_fields(row, dict(model_sha256=model_hash, data_sha256=val_hash), tag)
    _, config = read_metadata(io.BytesIO(model))
    require_fields(config, dict(
        algorithm=algorithm, seed=seed, run_type="main", dataset_name="sse48_baostock_v2",
        requested_timesteps=100000, environment=environment,
    ), tag)
    require_fields(config["data_hashes"], dict(
        val_csv=val_hash, train_csv=universe["csv_sha256"]["train_data.csv"],
    ), tag)
    contract = config["data_contract"]
    require_fields(contract, dict(
        ordered_tickers=universe["ordered_tickers"], ordered_indicators=universe["ordered_indicators"],
        execution_timing="finrl_same_close", validation_start=dates[0], validation_end=dates[-1],
    ), tag)
    run = read_json(files["run_manifest.json"])
    require_fields(run, dict(
        status="completed", algorithm=algorithm, seed=seed, model_training_run_type="main",
        split="validation", threshold_mode="none", threshold_config={}, deterministic=True,
        annualization=252, risk_free_rate=0, environment=environment,
        environment_code_sha256=contract["environment_code_sha256"],
        ordered_tickers=universe["ordered_tickers"],
        dates=dict(start=dates[0], end=dates[-1], observations=len(dates)),
    ), tag)
    require_fields(run["input_sha256"], dict(model=model_hash, data=val_hash), tag)
    require_fields(run["checks"], dict(
        cash_fee_reward_reconciliation=True, all_dates_replayed=True,
        model_and_data_unchanged=True, masks_enforced_when_configured=True,
    ), tag)
    for name in ("account_value.csv", "metrics.json"):
        check_text_hash(files[name], run["output_sha256"][name], f"{tag}/{name}")

    curve = pd.read_csv(io.BytesIO(files["account_value.csv"]), float_precision="round_trip")
    if curve["date"].tolist() != dates or curve["account_value"].iloc[0] != environment["initial_amount"]:
        raise ValueError(f"{tag}: wrong validation dates or initial capital")
    recomputed = curve_metrics(curve["account_value"])["sharpe"]
    metrics = read_json(files["metrics.json"])["strategy"]
    require_fields(metrics, dict(annualization=252, risk_free_rate=0, observations=len(dates)), tag)
    score = metrics["sharpe"]
    if recomputed is None or isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{tag}: undefined validation Sharpe")
    for value in (score, float(row["sharpe"])):
        if not math.isclose(value, recomputed, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{tag}: inconsistent validation Sharpe")
    return dict(
        algorithm=algorithm, seed=seed, split="validation", threshold_mode="none",
        sharpe=score, recomputed_sharpe=recomputed, model_sha256=model_hash, data_sha256=val_hash,
        model_path=model_path, validation_path=run_path,
        account_sha256=run["output_sha256"]["account_value.csv"],
        metrics_sha256=run["output_sha256"]["metrics.json"],
        manifest_sha256=hashlib.sha256(files["run_manifest.json"]).hexdigest(),
        environment_code_sha256=run["environment_code_sha256"],
    )


def evaluate(root: Path):
    universe = read_json((root / "config/sse48_baostock_v2_universe.json").read_bytes())
    environment = read_json((root / "config/train_model_p4_sac_tqc.json").read_bytes())["environment"]
    data = (root / "final_deliverables/P4/02_training_data/dataset_splits/val_data.csv").read_bytes()
    check_text_hash(data, universe["csv_sha256"]["val_data.csv"], "val_data.csv")
    dates = sorted(pd.read_csv(io.BytesIO(data), usecols=["date"])["date"].unique().tolist())
    if (len(dates), dates[0], dates[-1]) != (485, "2021-01-04", "2022-12-30"):
        raise ValueError("Unexpected SSE48 validation calendar")

    candidates = []
    with ZipFile(root / PACKAGE) as package:
        hashes = read_json(package.read("SHA256.json"))
        table = package.read(TABLE)
        if hashlib.sha256(table).hexdigest() != hashes[TABLE]:
            raise ValueError(f"SHA256 mismatch: {TABLE}")
        for row in csv.DictReader(io.StringIO(table.decode("utf-8-sig"))):
            artifacts = read_candidate(root, package, hashes, row)
            candidate = verify_candidate(row, *artifacts, universe, environment, dates)
            candidates.append(candidate)

    selected = choose(candidates)
    if len({c["model_sha256"] for c in candidates}) != len(candidates):
        raise ValueError("Duplicate model SHA256")
    if any(c["environment_code_sha256"] != selected["environment_code_sha256"] for c in candidates):
        raise ValueError("Environment code differs across candidates")
    sources = {
        "shared_environment": root / "src/trading_environment.py",
        "finrl_environment": root / "finrl/meta/env_stock_trading/env_stocktrading.py",
    }
    for name, path in sources.items():
        check_text_hash(path.read_bytes(), selected["environment_code_sha256"][name], name)
    candidates.sort(key=lambda c: (-c["sharpe"], ALGORITHMS.index(c["algorithm"]), c["seed"]))
    maximum = candidates[0]["sharpe"]
    for candidate in candidates:
        candidate["within_tolerance"] = maximum - candidate["sharpe"] <= TOLERANCE
        candidate["selected"] = candidate is selected
    tied_count = sum(c["within_tolerance"] for c in candidates)
    reason = "Highest validation Sharpe"
    if tied_count > 1:
        reason = "Within tolerance of maximum; first by protocol algorithm and seed order"
    return dict(
        protocol=PROTOCOL, protocol_sha256=sha256(root / PROTOCOL),
        candidate_table_sha256=hashes[TABLE], validation_start=dates[0], validation_end=dates[-1],
        observations=len(dates), annualization=252, risk_free_rate=0,
        metric="strategy.sharpe", maximum_sharpe=maximum, tie_tolerance=TOLERANCE,
        algorithm_order=list(ALGORITHMS), seed_order=list(SEEDS),
        reason=reason,
        candidates=candidates, selected=selected,
    )
