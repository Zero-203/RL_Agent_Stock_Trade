"""Plan T29 or run a frozen P3 matrix with resumable, independently checked validation."""
from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from backtest.data import sha256, write_json
from train_model.config import load_config


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validation_inputs(fold, environment):
    data = ROOT / "datasets/sse48_stage2" / fold
    baseline = ROOT / "results/p3_stage2/equal_weight" / fold
    dataset = read(data / "dataset_manifest.json")
    hashes = {name: sha256(data / name) for name in ("train_data.csv", "val_data.csv", "val_index.csv")}
    if dataset["fold_id"] != fold or any(dataset["outputs_sha256"][k] != v for k, v in hashes.items()):
        raise ValueError(f"Changed training or validation data for {fold}")
    ref = read(baseline / "run_manifest.json")
    expected = {k: environment[k] for k in ("initial_amount", "buy_cost_pct", "price_basis",
                                              "tradability_policy", "tech_indicator_list", "risk_indicator_col")}
    expected.update(suspension_policy="defer_reserved_cash", unit_mode="integer_virtual_units",
                    annualization=252, risk_free_rate=0.0)
    if (ref["split"] != "validation" or ref["status"] != "completed"
            or ref["strategy"] != "equal_weight_buy_and_hold"
            or ref["ordered_tickers"] != dataset["ordered_tickers"]
            or ref["input_sha256"]["data"] != hashes["val_data.csv"]
            or ref["input_sha256"]["market_index"] != hashes["val_index.csv"]
            or any(ref["config"][k] != v for k, v in expected.items())
            or ref["output_sha256"]["account_value.csv"] != sha256(baseline / "account_value.csv")):
        raise ValueError(f"Invalid equal-weight validation reference for {fold}")
    return {"train_sha256": hashes["train_data.csv"], "val_sha256": hashes["val_data.csv"],
            "benchmark_sha256": hashes["val_index.csv"],
            "equal_weight_sha256": ref["output_sha256"]["account_value.csv"]}


def matrix(config):
    if (config["environment"].get("env_version") != "v2_scale_invariant"
            or config["environment"].get("pilot_mode")
            or config["data"]["root_dir"] != "datasets/sse48_stage2"
            or config["data"]["train_file"] != "train_data.csv"
            or config["data"]["val_file"] != "val_data.csv"):
        raise ValueError("Use the G1 environment and stage-2 folds")
    for i in range(1, 5):
        fold = f"fold_{i}"
        inputs = validation_inputs(fold, config["environment"])
        for algo, seed in product(("ppo", "recurrentppo"), (42, 2024, 2026)):
            yield {
                "fold": fold, "algorithm": algo, "seed": seed,
                "requested": config["training"]["total_timesteps"],
                **inputs,
            }


def execute(job, base, dest):
    fold, algo, seed = job["fold"], job["algorithm"], job["seed"]
    cell = dest / fold / f"{algo}_{seed}"
    cell.mkdir(parents=True, exist_ok=True)
    completed = [p for p in cell.glob("*/r/*/*/run_manifest.json") if read(p)["status"] == "completed"]
    if not completed:
        attempt = cell / uuid4().hex[:6]
        attempt.mkdir()
        config = dict(base, output={"results_dir": str(attempt / "r"),
                                    "trained_models_dir": str(attempt / "m"),
                                    "tensorboard_log_dir": str(attempt / "l")})
        path = attempt / "config.json"
        write_json(path, config)
        with (attempt / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", "scripts/train_template.py", "--dataset", fold,
                            "--config", str(path), "--algorithm", algo, "--seed", str(seed),
                            "--run-type", "main"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        completed = list((attempt / "r" / fold).glob("*/run_manifest.json"))
    manifest, = completed
    run = read(manifest)
    cfg = run["effective_config"]
    if (run["status"] != "completed" or cfg["run_type"] != "main" or cfg["seed"] != seed
            or cfg["dataset_name"] != fold or cfg["algorithm"] != algo
            or cfg["requested_timesteps"] != job["requested"]
            or cfg["model_kwargs"] != base["algorithms"][algo] or cfg["environment"] != base["environment"]
            or cfg["data_hashes"] != {"train_csv": job["train_sha256"], "val_csv": job["val_sha256"]}):
        raise ValueError(f"Training inputs differ at {cell}")
    model = Path(run["artifacts"]["model_zip"])
    digest = sha256(model)
    checks = [p for p in cell.glob("check/*/p3_checks.json") if read(p)["training_run"] == run["run_id"]]
    if not checks:
        data = ROOT / "datasets/sse48_stage2" / fold
        subprocess.run([sys.executable, "scripts/validate_p3_replay.py", str(manifest),
                        "--output-root", str(cell / "check"), "--benchmark", str(data / "val_index.csv"),
                        "--equal-weight", str(ROOT / "results/p3_stage2/equal_weight" / fold / "account_value.csv")],
                       cwd=ROOT, check=True)
        checks = [p for p in cell.glob("check/*/p3_checks.json") if read(p)["training_run"] == run["run_id"]]
    check, = checks
    replay = read(check.parent / "run_manifest.json")
    metrics = check.parent / "metrics.json"
    audit = read(check)
    if (audit["model_sha256"] != digest or replay["split"] != "validation"
            or audit["algorithm"] != algo or not all(replay["checks"].values())
            or (algo == "recurrentppo" and not audit.get("lstm_calls_verified"))
            or replay["threshold_mode"] != "none" or replay["status"] != "completed"
            or any(sha256(check.parent / name) != replay["output_sha256"][name]
                   for name in ("account_value.csv", "actions.csv", "holdings.csv", "metrics.json"))
            or replay["input_sha256"] != {"model": digest, "data": job["val_sha256"],
                                          "market_index": job["benchmark_sha256"],
                                          "baseline_equal_weight": job["equal_weight_sha256"]}):
        raise ValueError(f"Validation mismatch at {cell}")
    return {**job, "actual": cfg["actual_timesteps"], "model_sha256": digest,
            "model": str(model.relative_to(dest)), "checks": str(check.relative_to(dest)),
            **read(metrics)["strategy"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Only after joint G2A freeze")
    args = parser.parse_args()
    config = load_config(args.config)
    jobs = list(matrix(config))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = {"config_sha256": sha256(args.config), "jobs": jobs}
    plan_path = out / "plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Changed inputs require a separate output directory")
    write_json(plan_path, plan)
    print(f"Planned {len(jobs)} runs in {out}", flush=True)
    if args.execute:
        rows = []
        for job in jobs:
            rows.append(execute(job, config, out))
            tmp = out / "candidates.tmp"
            with tmp.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(out / "candidates.csv")


if __name__ == "__main__":
    main()
