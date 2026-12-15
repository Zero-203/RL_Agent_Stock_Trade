"""Replay one fold of P4 checkpoints under the paired P3 validation conditions."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from backtest.data import read_metadata, sha256, write_json
from backtest.runner import prepare, run_backtest, summarize_runs
from p3_stage2_runs import validation_inputs
from select_p3_simple import PAIRS, STAGE2_CANDIDATES, select


def paired_models(paths, fold, pilot, data):
    if pilot and fold not in ("fold_1", "fold_2"):
        raise ValueError("Pilots are limited to development folds")
    expected = {pair for pair in PAIRS if not pilot or pair[1] == 42}
    inputs = {}
    hashes = {split + "_csv": sha256(data / (split + "_data.csv")) for split in ("train", "val")}
    common = None
    for path in paths:
        _, cfg = read_metadata(path)
        pair = (cfg["algorithm"], cfg["seed"])
        if pair not in expected or pair in inputs:
            raise ValueError(f"Unexpected or duplicate checkpoint: {pair}")
        if (cfg["dataset_name"] != fold or cfg["run_type"] != ("pilot" if pilot else "main")
                or cfg["environment"].get("env_version") != "v2_scale_invariant"
                or cfg["data_hashes"] != hashes or cfg["environment"].get("pilot_mode")):
            raise ValueError(f"Incompatible checkpoint: {path}")
        if common is not None and common != cfg["environment"]:
            raise ValueError("P4 checkpoints must share one environment for each comparison")
        common = cfg["environment"]
        inputs[pair] = path
    if set(inputs) != expected:
        raise ValueError(f"Missing checkpoints: {sorted(expected - set(inputs))}")
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=[f"fold_{i}" for i in range(1, 5)], required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    data = ROOT / "datasets/sse48_stage2" / args.fold
    models = paired_models(args.models, args.fold, args.pilot, data)
    validation = data / "val_data.csv"
    for path in models.values():
        _, env, _, _, cfg = prepare(path, validation, "validation")
        env.close()
    validation_inputs(args.fold, cfg["environment"])
    equal_weight = ROOT / "results/p3_stage2/equal_weight" / args.fold / "account_value.csv"
    args.output.mkdir(parents=True, exist_ok=False)
    manifests = []
    for pair, path in sorted(models.items()):
        for minimum in (None, *STAGE2_CANDIDATES):
            config = {} if minimum is None else {"rule": "notional_ratio_v1", "a_min": minimum}
            result = run_backtest(
                path, validation, args.output, split="validation", device=args.device,
                benchmark_path=data / "val_index.csv", baselines={"equal_weight": equal_weight},
                threshold_mode="simple" if config else "none", threshold_config=config,
            )
            manifests.append(Path(result["output"]) / "run_manifest.json")
            print("Verified", pair, config, flush=True)
    summary = args.output / "summary.csv"
    summarize_runs(manifests, summary)
    with summary.open(encoding="utf-8-sig", newline="") as handle:
        report = select(csv.DictReader(handle), fold=args.fold, pilot=args.pilot)
    report["summary_sha256"] = sha256(summary)
    write_json(args.output / "review.json", report)


if __name__ == "__main__":
    main()
