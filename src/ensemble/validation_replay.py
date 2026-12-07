"""Rebuild the frozen validation jobs for the public backtest CLI."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from backtest.data import sha256, write_json
from ensemble.selection import PACKAGE, read_json


def copy_recorded_text(source, target, expected):
    """Restore archived line endings in an isolated copy, keeping hash checks enabled."""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Cannot reproduce recorded bytes for {source}")
    target.write_bytes(data)


def run_validation(root: Path, output: Path, candidates, conditions):
    """Keep inputs beside the runs so the paths recorded by backtest.py remain usable."""
    inputs = output / "inputs"
    inputs.mkdir(parents=True)
    for name in ("src", "finrl"):
        shutil.copytree(root / name, inputs / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (inputs / "scripts").mkdir()
    entry = inputs / "scripts/backtest.py"
    shutil.copyfile(root / "scripts/backtest.py", entry)
    code_hashes = candidates[0]["environment_code_sha256"]
    for name, path in (
        ("shared_environment", "src/trading_environment.py"),
        ("finrl_environment", "finrl/meta/env_stock_trading/env_stocktrading.py"),
    ):
        copy_recorded_text(root / path, inputs / path, code_hashes[name])

    p4 = root / "final_deliverables/P4"
    universe = read_json((root / "config/sse48_baostock_v2_universe.json").read_bytes())
    for name in ("val_data.csv", "val_index.csv"):
        source = p4 / "02_training_data/dataset_splits" / name
        copy_recorded_text(source, inputs / name, universe["csv_sha256"][name])
    baseline = p4 / "03_backtest_data/equal_weight_baseline"
    baseline_hash = read_json((baseline / "run_manifest.json").read_bytes())["output_sha256"]
    copy_recorded_text(baseline / "account_value.csv", inputs / "equal_weight.csv",
                       baseline_hash["account_value.csv"])

    models = {}
    with ZipFile(root / PACKAGE) as archive:
        for candidate in candidates:
            path, _, member = candidate["model_path"].partition("!")
            if member:
                if path != PACKAGE:
                    raise ValueError(f"Unexpected P3 archive {path}")
                model = inputs / Path(member).name
                model.write_bytes(archive.read(member))
            else:
                model = root / path
            if sha256(model) != candidate["model_sha256"]:
                raise ValueError(f"Model hash mismatch: {model}")
            models[candidate["model_sha256"]] = str(model)

    runs = output / "runs"
    defaults = dict(data_path=str(inputs / "val_data.csv"), split="validation", device="cpu",
                    benchmark_path=str(inputs / "val_index.csv"), output_root=str(runs),
                    baselines={"equal_weight": str(inputs / "equal_weight.csv")})
    jobs = [
        dict(model_path=models[condition["model_sha256"]],
             threshold_mode=condition["threshold_mode"], threshold_config=condition["threshold_config"])
        for condition in conditions
    ]
    if len(jobs) != 24:
        raise ValueError("Expected the 24 frozen validation conditions")
    config = inputs / "batch.json"
    write_json(config, {"defaults": defaults, "jobs": jobs, "summary_output": str(runs / "summary.csv")})
    subprocess.run([sys.executable, str(entry), "batch", "--config", str(config)], check=True)
    return runs
