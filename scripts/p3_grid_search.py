"""Run the P3 supplementary grid on the training and validation splits only."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from backtest.metrics import curve_metrics
from train_model import load_config, run_training

DATASET = "sse48_baostock_v2"
STEPS = 4096
SEEDS = (42, 2024, 2026)
ALGORITHMS = ("ppo", "recurrentppo")
# Enumerate baseline first. In a numerical tie prefer the earliest pair.
GRID = list(itertools.product((0.00025, 0.0001), (0.01, 0.0)))
KEYS = ["algorithm", "learning_rate", "ent_coef"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(manifest, dates):
    config = manifest["effective_config"]
    artifacts = manifest["artifacts"]
    if config["actual_timesteps"] != STEPS or not Path(artifacts["model_zip"]).is_file():
        raise ValueError("Missing model or unexpected training budget")
    curve = pd.read_csv(artifacts["validation_account_value"])
    if curve["date"].tolist() != dates or curve["account_value"].iloc[0] != config["environment"]["initial_amount"]:
        raise ValueError("Validation dates or starting capital differ from the protocol")
    metrics = curve_metrics(curve["account_value"])
    return {
        "algorithm": config["algorithm"], "seed": config["seed"],
        "learning_rate": config["model_kwargs"]["learning_rate"],
        "ent_coef": config["model_kwargs"]["ent_coef"],
        "actual_timesteps": config["actual_timesteps"], "observations": metrics["observations"],
        "sharpe": metrics["sharpe"], "total_return": metrics["total_return"],
        "max_drawdown": metrics["max_drawdown"],
        "manifest": Path(artifacts["manifest"]).relative_to(ROOT).as_posix()
        if Path(artifacts["manifest"]).is_relative_to(ROOT) else artifacts["manifest"],
    }


def summarize(trials):
    baseline = trials[(trials.learning_rate == GRID[0][0]) & (trials.ent_coef == GRID[0][1])]
    paired = trials.merge(baseline[["algorithm", "seed", "sharpe"]].rename(
        columns={"sharpe": "baseline_sharpe"}), on=["algorithm", "seed"], validate="many_to_one")
    paired["sharpe_delta"] = paired.sharpe - paired.baseline_sharpe
    summary = paired.groupby(KEYS, sort=False).agg(
        valid_seeds=("sharpe", "count"), mean_sharpe=("sharpe", "mean"),
        mean_return=("total_return", "mean"), mean_max_drawdown=("max_drawdown", "mean"),
        mean_sharpe_delta=("sharpe_delta", "mean"),
        improved_seeds=("sharpe_delta", lambda values: (values > 1e-9).sum()),
    ).reset_index()
    summary["selected"] = False
    for _, group in summary.groupby("algorithm", sort=False):
        eligible = group[group.valid_seeds == len(SEEDS)]
        tied = eligible[eligible.mean_sharpe >= eligible.mean_sharpe.max() - 1e-9]
        if not tied.empty:
            summary.loc[tied.index[0], "selected"] = True
    return paired, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "p3_grid_v1")
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_file = ROOT / "config" / "train_model_p3_ppo.json"
    base = load_config(config_file)
    data = ROOT / base["data"]["root_dir"] / DATASET
    splits = {name + "_csv": sha256(data / base["data"][name + "_file"]) for name in ("train", "val")}
    dates = sorted(pd.read_csv(data / base["data"]["val_file"], usecols=["date"]).date.unique())
    if not torch.cuda.is_available():
        raise RuntimeError("The GPU is required for this grid")
    plan = {
        "base_config_sha256": sha256(config_file), "data_hashes": splits,
        "dataset": DATASET, "algorithms": ALGORITHMS, "seeds": SEEDS, "steps": STEPS,
        "learning_rate_ent_coef_pairs": GRID, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "metric": "Mean validation Sharpe, 252 periods, zero risk-free rate",
        "eligibility": "All three seed Sharpes required; ties within 1e-9 follow pair order",
    }
    protocol = json.dumps(plan, indent=2)
    plan_file = out / "plan.json"
    if plan_file.exists() and plan_file.read_text(encoding="utf-8") != protocol:
        raise ValueError("Existing grid uses a different protocol. Specify a fresh output directory.")
    plan_file.write_text(protocol, encoding="utf-8")
    rows = []
    for algo, (lr, entropy), seed in itertools.product(ALGORITHMS, GRID, SEEDS):
        config = copy.deepcopy(base)
        params = config["algorithms"][algo]
        params.update(learning_rate=lr, ent_coef=entropy)
        trial = out / f"{algo}_{GRID.index((lr, entropy))}_{seed}"
        completed = []
        for path in trial.glob("*/runs/*/*/run_manifest.json"):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest["status"] == "completed":
                completed.append(manifest)
        if len(completed) > 1:
            raise ValueError(f"Multiple completed runs for {trial}")
        if completed:
            manifest = completed[0]
        else:
            attempt = trial / uuid4().hex[:6]
            config["output"] = {key: str(attempt / directory) for key, directory in (
                ("trained_models_dir", "models"), ("tensorboard_log_dir", "logs"), ("results_dir", "runs"))}
            manifest = run_training(config=config, dataset_name=DATASET, algorithm=algo, seed=seed,
                                    project_root=ROOT, total_timesteps=STEPS, run_type="pilot", device="cuda")
        effective = manifest["effective_config"]
        if (effective["model_kwargs"] != params or effective["environment"] != base["environment"]
                or effective["data_hashes"] != splits or effective["seed"] != seed
                or effective["algorithm"] != algo or effective["run_type"] != "pilot" or effective["device"] != "cuda"):
            raise ValueError(f"Trial identity mismatch in {trial}")
        rows.append(score(manifest, dates))
        print(f"GRID {len(rows)}/24 {algo} {lr} {entropy} {seed}", flush=True)
    paired, summary = summarize(pd.DataFrame(rows))
    paired.to_csv(out / "trials.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
