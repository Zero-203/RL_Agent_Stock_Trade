"""Stage-2 P4 unit tests (T27 & annual-reset equal-weight baseline).

Verifies:
1. ``config/train_model_stage2_p4.json`` builds SAC and TQC on ``ScaleInvariantTradingEnv`` (v2).
2. Strict ``delta > delta_threshold`` equality boundary on v2 observations.
3. Closed-loop diagnostics distinguish ``immediate_entry``, ``delayed_entry`` (Day-0 rejected),
   ``full_cash``, near-cash / excessive rejection, and unthresholded baseline.
4. ``propose_stage2_critic_candidates`` excludes determinable ``full_cash`` and near-cash thresholds.
5. ``select_critic_threshold(..., rule_version='p4_val_closed_loop_v2')`` disqualifies ``full_cash``,
   near-cash, excessive-rejection (>85%), and trivial under-filtering (<5%) candidates, not ranking
   solely by raw Sharpe, and records ``no_eligible_candidate`` cleanly when all candidates fail.
6. Annual-reset ``run_equal_weight_folds`` resets capital per fold and emits portfolio diversification metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from backtest.data import DEFAULT_INDICATORS, write_json
from backtest.runner import threshold_identity, threshold_implementation_sha256
from baselines import EqualWeightConfig, run_equal_weight_folds
from sac import SACConfig, SB3SACWrapper
from thresholds import (
    RULE,
    STAGE2_SELECTION_RULE_VERSION,
    apply_critic_threshold,
    probe_critic_threshold_closed_loop,
    propose_stage2_critic_candidates,
    select_critic_threshold,
)
from trading_environment import build_environment
from train_model.config import validate_algorithm_config
from train_model.runner import build_model


def _make_v2_frame(periods: int = 18) -> pd.DataFrame:
    rows = []
    dates = pd.bdate_range("2022-01-04", periods=periods)
    base_prices = {"600010.SS": 3.2, "600519.SS": 1750.0, "601318.SS": 45.0}
    prev = dict(base_prices)
    for idx, dt in enumerate(dates):
        for t_idx, (tic, _) in enumerate(base_prices.items()):
            pct = 0.018 if (idx + t_idx) % 2 == 0 else -0.011
            price = round(prev[tic] * (1.0 + pct), 4)
            row = {
                "date": dt.strftime("%Y-%m-%d"),
                "tic": tic,
                "open": price,
                "high": price * 1.01,
                "low": price * 0.99,
                "close": price,
                "previous_close": prev[tic],
                "volume": 100_000,
                "day": int(dt.dayofweek),
                "turbulence": 0.0,
                "tradable": True,
            }
            prev[tic] = price
            for ind in DEFAULT_INDICATORS:
                row[ind] = 50.0 if ind in ("rsi_30", "dx_30") else (price if "sma" in ind or "boll" in ind else 0.05)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["day_index"] = df["date"].factorize()[0]
    df = df.set_index("day_index")
    df.index.name = ""
    return df


def _v2_env_cfg() -> dict:
    return {
        "env_version": "v2_scale_invariant",
        "hmax": 100,
        "initial_amount": 1_000_000,
        "buy_cost_pct": 0.001,
        "sell_cost_pct": 0.001,
        "reward_scaling": 1.0,
        "action_notional_ratio": 0.05,
        "concentration_lambda": 0.0015,
        "observation_clipping": 0.25,
        "random_episode_start": False,
        "episode_length": 10,
        "tech_indicator_list": list(DEFAULT_INDICATORS),
        "risk_indicator_col": "turbulence",
        "turbulence_threshold": None,
        "price_basis": "adjusted_virtual_units",
        "tradability_policy": "enforce_column",
    }


class TestStage2P4CriticAndBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp.name)
        self.frame = _make_v2_frame(18)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_env(self, training: bool = False):
        return build_environment(self.frame.copy(), _v2_env_cfg(), training=training)

    def test_stage2_p4_config_builds_sac_and_tqc_on_v2_env(self) -> None:
        cfg = json.loads((ROOT / "config" / "train_model_stage2_p4.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["environment"]["env_version"], "v2_scale_invariant")
        vec_env, _ = self._make_env(training=True).get_sb_env()
        for algo in ("sac", "tqc"):
            validate_algorithm_config(cfg, algo)
            kwargs = dict(cfg["algorithms"][algo], buffer_size=64)
            model = build_model(
                algo,
                vec_env,
                kwargs,
                seed=42,
                tensorboard_log=self.tmp_path / "tb",
                device="cpu",
                policy=cfg["training"]["policy"],
            )
            self.assertEqual(model.batch_size, 256)
            self.assertEqual(model.critic.n_critics, 2)

    def test_closed_loop_probe_and_candidate_proposal_exclude_full_cash(self) -> None:
        sac_cfg = SACConfig(
            learning_rate=1e-3,
            buffer_size=64,
            learning_starts=4,
            batch_size=8,
            net_arch=(16, 16),
            n_critics=2,
        )
        wrapper = SB3SACWrapper.from_env(self._make_env(training=True), sac_cfg, seed=7, device="cpu")
        wrapper.learn(total_timesteps=16)

        obs, _ = self._make_env(training=False).reset(seed=7)
        act, _ = wrapper.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        act = np.asarray(act, dtype=np.float32).reshape(-1)
        _, info_probe = apply_critic_threshold(
            act,
            {"rule": RULE, "summary": "min_q", "delta_threshold": -1e9},
            model=wrapper.model,
            obs=np.asarray(obs, dtype=np.float32),
            algorithm="sac",
        )
        exact_d0 = info_probe["critic_delta"]

        # Exact equality delta == delta_threshold must be REJECTED (strict >)
        zeroed, eq_info = apply_critic_threshold(
            act,
            {"rule": RULE, "summary": "min_q", "delta_threshold": exact_d0},
            model=wrapper.model,
            obs=np.asarray(obs, dtype=np.float32),
            algorithm="sac",
        )
        self.assertFalse(eq_info["accepted"])
        self.assertTrue(np.all(zeroed == 0.0))

        # Closed-loop probe with absurdly high threshold -> full_cash
        full_cash_probe = probe_critic_threshold_closed_loop(
            wrapper.model,
            self._make_env(training=False),
            algorithm="sac",
            summary="min_q",
            delta_threshold=1e6,
            seed=7,
        )
        self.assertEqual(full_cash_probe["entry_status"], "full_cash")
        self.assertTrue(full_cash_probe["day0_rejected"])
        self.assertEqual(full_cash_probe["trade_count"], 0)
        self.assertAlmostEqual(full_cash_probe["vector_rejection_rate"], 1.0)

        proposal = propose_stage2_critic_candidates(
            wrapper.model,
            lambda: self._make_env(training=False),
            algorithm="sac",
            summary="min_q",
            seed=7,
        )
        self.assertIn("unthresholded_baseline", proposal)
        for detail in proposal["recommended_candidate_details"]:
            self.assertNotEqual(detail["entry_status"], "full_cash")
            self.assertLessEqual(detail["vector_rejection_rate"], 0.85)

    def _write_synthetic_run(
        self,
        sub_name: str,
        *,
        seed: int,
        mode: str,
        delta_thr: float | None,
        sharpe: float | None,
        total_return: float,
        mean_exposure: float,
        rejection_rate: float | None,
        trade_dates: list[str],
        day0_accepted: bool = True,
    ) -> Path:
        run_dir = self.tmp_path / sub_name
        run_dir.mkdir(parents=True, exist_ok=True)
        impl_sha = threshold_implementation_sha256()
        cfg = {} if mode == "none" else {"rule": RULE, "summary": "min_q", "delta_threshold": float(delta_thr)}
        cond = threshold_identity(mode, cfg, impl_sha)
        manifest = {
            "status": "completed",
            "algorithm": "sac",
            "seed": seed,
            "split": "validation",
            "dataset_name": "fold_1",
            "model_training_run_type": "main",
            "annualization": 252,
            "risk_free_rate": 0.0,
            "environment": _v2_env_cfg(),
            "environment_code_sha256": {"shared_environment": "env_sha_v2"},
            "input_sha256": {"model": f"model_sha_s{seed}", "data": "val_fold1_sha"},
            **cond,
        }
        metrics = {
            "strategy": {
                "sharpe": sharpe,
                "total_return": total_return,
                "max_drawdown": -0.10,
                "trade_count": len(trade_dates) * 3,
                "mean_exposure": mean_exposure,
                "effective_n": 18.0 if trade_dates else None,
                "top1_weight_mean": 0.08 if trade_dates else 0.0,
                "top5_weight_mean": 0.32 if trade_dates else 0.0,
                "threshold_vector_rejection_rate": rejection_rate,
            }
        }
        dates = ["2022-01-04", "2022-01-05", "2022-01-06", "2022-01-07"]
        act_rows = [
            {
                "date": d,
                "tic": "600519.SS",
                "threshold_accepted": (day0_accepted if idx == 0 else True),
                "critic_delta": 0.25 if idx == 0 else 0.40,
            }
            for idx, d in enumerate(dates)
        ]
        tr_rows = [{"date": d, "tic": "600519.SS", "filled_shares": 2} for d in trade_dates]
        pd.DataFrame(act_rows).to_csv(run_dir / "actions.csv", index=False)
        pd.DataFrame(tr_rows, columns=["date", "tic", "filled_shares"]).to_csv(run_dir / "trades.csv", index=False)
        write_json(run_dir / "metrics.json", metrics)
        mpath = run_dir / "run_manifest.json"
        write_json(mpath, manifest)
        return mpath

    def test_v2_closed_loop_selection_rejects_near_cash_high_rejection_and_records_delayed_entry(self) -> None:
        manifests = []
        for s in (42, 2024):
            # Baseline none
            manifests.append(
                self._write_synthetic_run(
                    f"none_s{s}",
                    seed=s,
                    mode="none",
                    delta_thr=None,
                    sharpe=0.35,
                    total_return=0.05,
                    mean_exposure=0.88,
                    rejection_rate=None,
                    trade_dates=["2022-01-04", "2022-01-05"],
                )
            )
            # Candidate A: higher raw Sharpe (0.95!) BUT near-cash 96% rejection & 2% exposure -> MUST BE DISQUALIFIED
            manifests.append(
                self._write_synthetic_run(
                    f"near_cash_s{s}",
                    seed=s,
                    mode="critic",
                    delta_thr=0.50,
                    sharpe=0.95,
                    total_return=0.01,
                    mean_exposure=0.02,
                    rejection_rate=0.96,
                    trade_dates=["2022-01-06"],
                    day0_accepted=False,
                )
            )
            # Candidate B: trivial 1% rejection (<5% min band) -> MUST BE DISQUALIFIED
            manifests.append(
                self._write_synthetic_run(
                    f"trivial_s{s}",
                    seed=s,
                    mode="critic",
                    delta_thr=0.0,
                    sharpe=0.60,
                    total_return=0.06,
                    mean_exposure=0.88,
                    rejection_rate=0.01,
                    trade_dates=["2022-01-04", "2022-01-05"],
                    day0_accepted=True,
                )
            )
            # Candidate C: valid delayed entry (Day 0 rejected, enters on Day 1), 35% rejection, 72% exposure -> WINNER
            manifests.append(
                self._write_synthetic_run(
                    f"valid_s{s}",
                    seed=s,
                    mode="critic",
                    delta_thr=0.30,
                    sharpe=0.52,
                    total_return=0.08,
                    mean_exposure=0.72,
                    rejection_rate=0.35,
                    trade_dates=["2022-01-05", "2022-01-06"],
                    day0_accepted=False,
                )
            )
            # Candidate D: full cash on seed 2024
            manifests.append(
                self._write_synthetic_run(
                    f"full_cash_s{s}",
                    seed=s,
                    mode="critic",
                    delta_thr=0.80,
                    sharpe=None if s == 2024 else 0.40,
                    total_return=0.0,
                    mean_exposure=0.0 if s == 2024 else 0.50,
                    rejection_rate=1.0 if s == 2024 else 0.50,
                    trade_dates=[] if s == 2024 else ["2022-01-05"],
                    day0_accepted=False,
                )
            )

        out_json = self.tmp_path / "selection_v2.json"
        rec = select_critic_threshold(
            manifests,
            algorithm="sac",
            expected_seeds=[42, 2024],
            rule_version=STAGE2_SELECTION_RULE_VERSION,
            output_path=out_json,
            fold_name="fold_1",
        )
        self.assertEqual(rec["selection_status"], "selected")
        self.assertEqual(rec["fold"], "fold_1")
        self.assertAlmostEqual(rec["selected"]["threshold_config"]["delta_threshold"], 0.30)
        self.assertEqual(rec["selected"]["closed_loop_summary"]["day0_rejected_seeds"], [42, 2024])
        self.assertEqual(rec["selected"]["closed_loop_summary"]["delayed_entry_seeds"], [42, 2024])

        reasons_by_thr = {c["delta_threshold"]: c["ineligible_reason"] for c in rec["candidates"] if not c["eligible"]}
        self.assertIn("near_cash", reasons_by_thr[0.50])
        self.assertIn("insufficient_mean_rejection", reasons_by_thr[0.0])
        self.assertIn("full_cash", reasons_by_thr[0.80])

    def test_v2_selection_reports_failed_when_no_candidate_qualifies(self) -> None:
        m1 = self._write_synthetic_run(
            "only_cash_s42",
            seed=42,
            mode="critic",
            delta_thr=0.90,
            sharpe=None,
            total_return=0.0,
            mean_exposure=0.0,
            rejection_rate=1.0,
            trade_dates=[],
            day0_accepted=False,
        )
        rec = select_critic_threshold(
            [m1],
            algorithm="sac",
            expected_seeds=[42],
            rule_version=STAGE2_SELECTION_RULE_VERSION,
        )
        self.assertEqual(rec["selection_status"], "failed")
        self.assertEqual(rec["selection_reason"], "no_eligible_candidate")
        self.assertIsNone(rec["selected"])

    def test_annual_reset_equal_weight_folds(self) -> None:
        folds_root = self.tmp_path / "folds"
        for fk in ("fold_1", "fold_2"):
            fdir = folds_root / fk
            fdir.mkdir(parents=True, exist_ok=True)
            df = _make_v2_frame(10)
            df.to_csv(fdir / "val_data.csv", index=False)
        res = run_equal_weight_folds(
            folds_root,
            self.tmp_path / "ew_out",
            folds=("fold_1", "fold_2"),
            config=EqualWeightConfig(initial_amount=300_000.0),
            split="validation",
        )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(len(res["folds"]), 2)
        for row in res["folds"]:
            self.assertAlmostEqual(row["initial_value"], 300_000.0)
            self.assertIsNotNone(row["effective_n"])
            self.assertGreater(row["effective_n"], 2.0)


if __name__ == "__main__":
    unittest.main()
