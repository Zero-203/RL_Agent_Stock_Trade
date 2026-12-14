"""P4 CLI utility: scan validation Critic deltas (Stage-1 & Stage-2 closed-loop calibration), select thresholds, & cross-check SAC/TQC."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
import torch
torch.set_num_threads(1)

from backtest.data import DEFAULT_INDICATORS, write_json
from backtest.runner import prepare
from sac import SACConfig, SB3SACWrapper, TorchSACAgent, scan_sac_critic_deltas
from thresholds import (
    SELECTION_RULE_VERSION,
    STAGE2_SELECTION_RULE_VERSION,
    SUPPORTED_SELECTION_RULES,
    propose_stage2_critic_candidates,
    select_critic_threshold,
)
from tqc import SB3TQCWrapper, TQCConfig, TorchTQCAgent, scan_tqc_critic_deltas
from trading_environment import build_environment


def _synthetic_env(periods: int = 20, v2: bool = False):
    rows = []
    dates = pd.bdate_range("2021-01-04", periods=periods)
    base_prices = {"600000.SS": 4.2, "600519.SS": 1650.0, "601318.SS": 48.0}
    prev_prices = dict(base_prices)
    for idx, dt in enumerate(dates):
        for t_idx, (tic, base_p) in enumerate(base_prices.items()):
            step_pct = (0.015 if (idx + t_idx) % 2 == 0 else -0.01)
            price = round(prev_prices[tic] * (1.0 + step_pct), 4)
            row: dict[str, Any] = {
                "date": dt.strftime("%Y-%m-%d"),
                "tic": tic,
                "open": price,
                "high": price * 1.01,
                "low": price * 0.99,
                "close": price,
                "previous_close": prev_prices[tic],
                "volume": 50_000,
                "day": int(dt.dayofweek),
                "turbulence": 0.0,
                "tradable": True,
            }
            prev_prices[tic] = price
            row.update({ind: 0.01 * (idx + 1) for ind in DEFAULT_INDICATORS})
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["day_index"] = frame["date"].factorize()[0]
    frame = frame.set_index("day_index")
    frame.index.name = ""
    cfg: dict[str, Any] = {
        "initial_amount": 100_000,
        "hmax": 50,
        "buy_cost_pct": 0.001,
        "sell_cost_pct": 0.001,
        "reward_scaling": 1.0 if v2 else 1e-4,
        "tech_indicator_list": list(DEFAULT_INDICATORS),
        "risk_indicator_col": "turbulence",
        "turbulence_threshold": None,
        "print_verbosity": 100_000,
        "price_basis": "adjusted_virtual_units",
        "tradability_policy": "enforce_column",
    }
    if v2:
        cfg.update(
            {
                "env_version": "v2_scale_invariant",
                "action_notional_ratio": 0.05,
                "concentration_lambda": 0.0015,
                "observation_clipping": 0.25,
                "random_episode_start": False,
                "episode_length": None,
            }
        )
    return build_environment(frame, cfg, training=False)


def cmd_scan(args: argparse.Namespace) -> int:
    # Enforce validation-only split via backtest.runner.prepare so test CSVs can never be scanned
    frame, env, tickers, _, effective = prepare(
        args.model,
        args.data,
        split="validation",
        train_data=args.train_data,
        validation_data=args.validation_data,
        metadata_path=args.metadata,
    )
    algorithm = effective["algorithm"].lower()
    seed = int(effective.get("seed", 0))
    if algorithm == "sac":
        wrapper = SB3SACWrapper.load(args.model, device=args.device)
        summary_name = args.summary or "min_q"
        report = scan_sac_critic_deltas(wrapper.model, env, summary=summary_name, seed=seed)
    elif algorithm == "tqc":
        wrapper = SB3TQCWrapper.load(args.model, device=args.device)
        summary_name = args.summary or "truncated_quantile_mean"
        report = scan_tqc_critic_deltas(wrapper.model, env, summary=summary_name, seed=seed)
    else:
        raise ValueError(f"Critic delta scan supports only 'sac' or 'tqc', got {algorithm!r}")

    daily_df: pd.DataFrame = report.pop("daily_records")
    report["day0_delta"] = float(daily_df["critic_delta"].iloc[0]) if len(daily_df) else None
    report["model_path"] = str(Path(args.model).resolve())
    report["data_path"] = str(Path(args.data).resolve())
    report["dataset_name"] = effective.get("dataset_name")
    report["environment_version"] = effective["environment"].get("env_version", "v1")
    report["model_run_type"] = effective.get("run_type", "unknown")
    report["seed"] = seed

    if args.propose_candidates:
        env_cfg = copy.deepcopy(effective["environment"])
        closed_loop_proposal = propose_stage2_critic_candidates(
            wrapper.model,
            lambda: build_environment(frame, copy.deepcopy(env_cfg), training=False),
            algorithm=algorithm,
            summary=summary_name,
            seed=seed,
            ordered_tickers=tickers,
            max_candidates=args.max_candidates,
            min_rejection_rate=args.min_rejection_rate,
            max_rejection_rate=args.max_rejection_rate,
            min_mean_exposure=args.min_mean_exposure,
        )
        report["closed_loop_proposal"] = closed_loop_proposal

    if args.output:
        out_json = Path(args.output)
        out_csv = out_json.with_name(out_json.stem + "_daily.csv")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        daily_df.to_csv(out_csv, index=False)
        report["daily_csv"] = str(out_csv.resolve())
        write_json(out_json, report)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_compare_impl(args: argparse.Namespace) -> int:
    timesteps = int(args.timesteps)
    algorithms = ("sac", "tqc") if args.algorithm == "both" else (args.algorithm,)
    results: dict[str, Any] = {}
    for algo in algorithms:
        if algo == "sac":
            cfg = SACConfig(
                learning_rate=1e-3,
                buffer_size=128,
                learning_starts=4,
                batch_size=8,
                net_arch=(16, 16),
                n_critics=2,
            )
            sb3_agent = SB3SACWrapper.from_env(_synthetic_env(v2=args.v2), cfg, seed=args.seed, device="cpu")
            sb3_agent.learn(total_timesteps=timesteps)
            obs, _ = _synthetic_env(v2=args.v2).reset(seed=0)
            sb3_diag = sb3_agent.inspect_critic(obs)

            torch_agent = TorchSACAgent(env=_synthetic_env(v2=args.v2), config=cfg, seed=args.seed, device="cpu")
            torch_agent.learn(total_timesteps=timesteps)
            torch_diag = torch_agent.critic_delta(obs, summary="min_q")
            results["sac"] = {
                "sb3_updates": int(getattr(sb3_agent.model, "_n_updates", 0)),
                "torch_updates": int(torch_agent._n_updates),
                "sb3_delta_min_q": sb3_diag["delta_min_q"],
                "torch_delta_min_q": torch_diag["critic_delta"],
                "action_dim": int(len(sb3_diag["policy_action"])),
            }
        else:
            cfg_tqc = TQCConfig(
                learning_rate=1e-3,
                buffer_size=128,
                learning_starts=4,
                batch_size=8,
                net_arch=(16, 16),
                n_critics=2,
                n_quantiles=10,
                top_quantiles_to_drop_per_net=2,
            )
            sb3_tqc = SB3TQCWrapper.from_env(_synthetic_env(v2=args.v2), cfg_tqc, seed=args.seed, device="cpu")
            sb3_tqc.learn(total_timesteps=timesteps)
            obs, _ = _synthetic_env(v2=args.v2).reset(seed=0)
            sb3_diag = sb3_tqc.inspect_critic(obs)

            torch_tqc = TorchTQCAgent(env=_synthetic_env(v2=args.v2), config=cfg_tqc, seed=args.seed, device="cpu")
            torch_tqc.learn(total_timesteps=timesteps)
            torch_diag = torch_tqc.critic_delta(obs, summary="truncated_quantile_mean")
            results["tqc"] = {
                "sb3_updates": int(getattr(sb3_tqc.model, "_n_updates", 0)),
                "torch_updates": int(torch_tqc._n_updates),
                "sb3_delta_truncated": sb3_diag["delta_truncated_quantile_mean"],
                "sb3_overestimation_gap": sb3_diag["overestimation_gap_policy"],
                "torch_delta_truncated": torch_diag["critic_delta"],
                "torch_overestimation_gap": torch_diag["policy_overestimation_gap"],
                "action_dim": int(len(sb3_diag["policy_action"])),
            }

    payload = {
        "status": "passed",
        "synthetic_only": True,
        "env_version": "v2_scale_invariant" if args.v2 else "v1",
        "timesteps": timesteps,
        "results": results,
    }
    if args.output:
        write_json(Path(args.output), payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P4 SAC/TQC Critic diagnostics, candidate calibration, and selection")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="Scan validation-split Critic deltas and closed-loop candidate entry/rejection")
    scan.add_argument("--model", required=True, help="Trained SB3/sb3-contrib .zip model archive")
    scan.add_argument("--data", required=True, help="Validation CSV recorded during training")
    scan.add_argument("--summary", help="Override summary (default: min_q for SAC, truncated_quantile_mean for TQC)")
    scan.add_argument("--device", default="cpu")
    scan.add_argument("--train-data", help="Relocated training CSV if needed for legacy metadata")
    scan.add_argument("--validation-data", help="Relocated validation CSV if needed")
    scan.add_argument("--metadata", help="Optional external metadata JSON")
    scan.add_argument(
        "--propose-candidates",
        action="store_true",
        help="Run Stage-2 closed-loop candidate generation & filter out full-cash / near-cash candidates",
    )
    scan.add_argument("--max-candidates", type=int, default=4)
    scan.add_argument("--min-rejection-rate", type=float, default=0.05)
    scan.add_argument("--max-rejection-rate", type=float, default=0.85)
    scan.add_argument("--min-mean-exposure", type=float, default=0.05)
    scan.add_argument("--output", help="Optional output JSON path (also writes *_daily.csv)")

    cmp_parser = sub.add_parser("compare-impl", help="Smoke-compare SB3 wrapper vs pure PyTorch SAC/TQC")
    cmp_parser.add_argument("--algorithm", choices=("sac", "tqc", "both"), default="both")
    cmp_parser.add_argument("--timesteps", type=int, default=16)
    cmp_parser.add_argument("--seed", type=int, default=7)
    cmp_parser.add_argument("--v2", action="store_true", help="Run smoke comparison on Stage-2 ScaleInvariantTradingEnv")
    cmp_parser.add_argument("--output", help="Optional output JSON path")

    sel_parser = sub.add_parser(
        "select",
        help="Select and freeze Critic threshold from validation run_manifest.json files",
    )
    sel_parser.add_argument("--algorithm", choices=("sac", "tqc"), required=True)
    sel_parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    sel_parser.add_argument("--seeds", nargs="+", type=int, help="Expected formal seed set (e.g. 42 2024 2026)")
    sel_parser.add_argument(
        "--rule",
        choices=SUPPORTED_SELECTION_RULES,
        default=SELECTION_RULE_VERSION,
        help=f"Selection rule version (default: {SELECTION_RULE_VERSION}; Stage-2: {STAGE2_SELECTION_RULE_VERSION})",
    )
    sel_parser.add_argument("--fold", help="Optional fold identifier (e.g. fold_1) recorded in the audit JSON")
    sel_parser.add_argument("--min-rejection-rate", type=float, default=0.05)
    sel_parser.add_argument("--max-rejection-rate", type=float, default=0.85)
    sel_parser.add_argument("--min-mean-exposure", type=float, default=0.05)
    sel_parser.add_argument("--min-active-sessions", type=int, default=1)
    sel_parser.add_argument("--tie-tolerance", type=float, default=1e-9)
    sel_parser.add_argument("--output", type=Path, required=True, help="Output P5 audit JSON path")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "scan":
            return cmd_scan(args)
        if args.command == "select":
            record = select_critic_threshold(
                args.manifests,
                algorithm=args.algorithm,
                expected_seeds=args.seeds,
                tie_tolerance=args.tie_tolerance,
                output_path=args.output,
                rule_version=args.rule,
                min_rejection_rate=args.min_rejection_rate,
                max_rejection_rate=args.max_rejection_rate,
                min_mean_exposure=args.min_mean_exposure,
                min_active_sessions=args.min_active_sessions,
                fold_name=args.fold,
            )
            print(json.dumps(record, ensure_ascii=False, indent=2))
            return 0 if record["selection_status"] == "selected" else 2
        return cmd_compare_impl(args)
    except Exception as exc:
        print(f"p4_critic_diagnostics error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
