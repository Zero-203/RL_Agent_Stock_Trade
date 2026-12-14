"""CLI entry point for the same-universe equal-weight buy-and-hold baseline (Stage-1 T06 & Stage-2 annual-reset folds)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from baselines.equal_weight import (
    EqualWeightConfig,
    SUSPENSION_POLICIES,
    UNIT_MODES,
    run_equal_weight_baseline,
    run_equal_weight_folds,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run same-universe equal-weight buy-and-hold baseline (single split or Stage-2 annual-reset folds)"
    )
    parser.add_argument("--data", type=Path, help="Single market split CSV (e.g. val_data.csv or trade_data.csv)")
    parser.add_argument(
        "--folds-root",
        type=Path,
        help="Stage-2 walk-forward root containing fold_1..fold_4 (runs annual full-cash reset per fold)",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=["fold_1", "fold_2", "fold_3", "fold_4"],
        help="Fold subdirectories to evaluate when --folds-root or --baseline-config is given",
    )
    parser.add_argument(
        "--baseline-config",
        type=Path,
        help="Optional Stage-2 baseline JSON (e.g. config/equal_weight_stage2.json)",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=PROJECT_ROOT / "config" / "train_model_p4_sac_tqc.json",
        help="Experiment JSON from which environment capital/cost/indicators are read",
    )
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--benchmark", type=Path, help="Optional index CSV for single --data mode")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "baselines")
    parser.add_argument("--output-name", help="Optional deterministic subdirectory name under --output-root")
    parser.add_argument("--suspension-policy", choices=SUSPENSION_POLICIES, default="defer_reserved_cash")
    parser.add_argument("--unit-mode", choices=UNIT_MODES, default="integer_virtual_units")
    parser.add_argument("--annualization", type=int, default=252)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.baseline_config is not None:
            b_raw = json.loads(args.baseline_config.read_text(encoding="utf-8"))
            c_sec = b_raw["config"]
            eq_cfg = EqualWeightConfig(
                initial_amount=float(c_sec["initial_amount"]),
                buy_cost_pct=float(c_sec["buy_cost_pct"]),
                tradability_policy=str(c_sec.get("tradability_policy", "enforce_column")),
                suspension_policy=str(c_sec.get("suspension_policy", "defer_reserved_cash")),
                unit_mode=str(c_sec.get("unit_mode", "integer_virtual_units")),
                price_basis=str(c_sec.get("price_basis", "adjusted_virtual_units")),
                risk_indicator_col=str(c_sec.get("risk_indicator_col", "turbulence")),
                tech_indicator_list=tuple(c_sec["tech_indicator_list"]),
                annualization=int(c_sec.get("annualization", 252)),
                risk_free_rate=float(c_sec.get("risk_free_rate", 0.0)),
            )
            folds_root = args.folds_root or (PROJECT_ROOT / b_raw["folds_root"])
            folds = args.folds if "--folds" in sys.argv else list(b_raw.get("folds", ["fold_1", "fold_2", "fold_3", "fold_4"]))
            result = run_equal_weight_folds(
                folds_root,
                args.output_root,
                folds=folds,
                config=eq_cfg,
                split=args.split,
            )
        elif args.folds_root is not None:
            raw_cfg = json.loads(args.train_config.read_text(encoding="utf-8"))
            env_section = raw_cfg.get("environment", raw_cfg)
            eq_cfg = EqualWeightConfig.from_environment_dict(
                env_section,
                suspension_policy=args.suspension_policy,
                unit_mode=args.unit_mode,
                annualization=args.annualization,
                risk_free_rate=args.risk_free_rate,
            )
            result = run_equal_weight_folds(
                args.folds_root,
                args.output_root,
                folds=args.folds,
                config=eq_cfg,
                split=args.split,
            )
        else:
            if args.data is None:
                raise ValueError("Specify either --data <CSV>, --folds-root <DIR>, or --baseline-config <JSON>")
            raw_cfg = json.loads(args.train_config.read_text(encoding="utf-8"))
            env_section = raw_cfg.get("environment", raw_cfg)
            eq_cfg = EqualWeightConfig.from_environment_dict(
                env_section,
                suspension_policy=args.suspension_policy,
                unit_mode=args.unit_mode,
                annualization=args.annualization,
                risk_free_rate=args.risk_free_rate,
            )
            result = run_equal_weight_baseline(
                args.data,
                args.output_root,
                config=eq_cfg,
                split=args.split,
                benchmark_path=args.benchmark,
                output_dir_name=args.output_name,
            )
    except Exception as exc:
        print(f"Equal-weight baseline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
