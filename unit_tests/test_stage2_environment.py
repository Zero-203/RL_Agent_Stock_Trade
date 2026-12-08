import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from backtest.data import DEFAULT_INDICATORS
from finrl.agents.stablebaselines3.models import DRLAgent
from train_model.config import load_config
from trading_environment import AdjustedTradingEnv, build_environment
from trading_environment_stage2 import ScaleInvariantTradingEnv


def fixture(periods=6):
    rows = []
    for day, date in enumerate(pd.bdate_range("2021-01-04", periods=periods)):
        for index, ticker in enumerate(("LOW", "HIGH")):
            close = (10.0 + day) if index == 0 else (100.0 + day * 2)
            row = {
                "date": date.strftime("%Y-%m-%d"),
                "tic": ticker,
                "open": close,
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "previous_close": close - (1 if day else 0),
                "volume": 10_000,
                "day": date.dayofweek,
                "turbulence": 0.0,
                "tradable": True,
                "macd": close * 0.01,
                "boll_ub": close * 1.1,
                "boll_lb": close * 0.9,
                "rsi_30": 50.0,
                "cci_30": 0.0,
                "dx_30": 20.0,
                "close_30_sma": close * 0.95,
                "close_60_sma": close * 0.90,
            }
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["date", "tic"]).reset_index(drop=True)
    day_index = {date: index for index, date in enumerate(frame["date"].drop_duplicates())}
    frame.index = pd.Index(frame["date"].map(day_index), name="")
    return frame


def config(**overrides):
    result = {
        "env_version": "v2_scale_invariant",
        "initial_amount": 2_000.0,
        "hmax": 100,
        "buy_cost_pct": 0.001,
        "sell_cost_pct": 0.001,
        "reward_scaling": 0.0001,
        "action_notional_ratio": 0.5,
        "concentration_lambda": 0.0015,
        "observation_clipping": 0.25,
        "random_episode_start": False,
        "episode_length": 3,
        "tech_indicator_list": DEFAULT_INDICATORS,
        "risk_indicator_col": "turbulence",
        "turbulence_threshold": None,
        "price_basis": "adjusted_virtual_units",
        "tradability_policy": "enforce_column",
        "print_verbosity": 1_000_000,
    }
    result.update(overrides)
    return result


class Stage2EnvironmentTests(unittest.TestCase):
    class ConstantModel:
        def __init__(self, action):
            self.action = np.asarray(action, dtype=float)

        def predict(self, observation, deterministic=True):
            return self.action[None, :].copy(), None

    def test_p1_stage2_config_example_passes_entry_validation(self):
        loaded = load_config(ROOT / "config" / "train_model_stage2_p1.example.json")
        self.assertEqual(loaded["environment"]["env_version"], "v2_scale_invariant")
        self.assertEqual(loaded["environment"]["episode_length"], 504)

    def test_v1_default_remains_raw_and_uses_hmax(self):
        cfg = config(env_version="v1", initial_amount=1_000.0)
        env = build_environment(fixture(), cfg)
        self.assertIsInstance(env, AdjustedTradingEnv)
        self.assertNotIsInstance(env, ScaleInvariantTradingEnv)
        obs, _ = env.reset(seed=7)
        self.assertIsInstance(obs, list)
        self.assertEqual(len(obs), 1 + 10 * 2)

    def test_v2_observation_is_481_contract_shape_for_sse48_dimensions(self):
        env = build_environment(fixture(), config())
        self.assertIsInstance(env, ScaleInvariantTradingEnv)
        obs, _ = env.reset(seed=7)
        self.assertEqual(obs.shape, (21,))
        self.assertTrue(np.isfinite(obs).all())
        self.assertAlmostEqual(obs[0], 1.0)
        self.assertTrue(np.allclose(obs[3:5], 0.0))

    def test_notional_action_is_price_normalized_and_reward_is_relative(self):
        env = build_environment(fixture(), config())
        env.reset(seed=7)
        public_requested = env.action_to_shares(np.array([1.0, 1.0]))
        obs, reward, terminated, truncated, info = env.step(np.array([1.0, 1.0]))
        requested = np.asarray(info["requested_shares"])
        self.assertTrue(np.array_equal(public_requested, requested.astype(int)))
        # The fixture is ticker-sorted as HIGH (100) and LOW (10).
        self.assertEqual(requested.tolist(), [10.0, 100.0])
        self.assertAlmostEqual(requested[0] * 100.0, 1000.0)
        self.assertAlmostEqual(requested[1] * 10.0, 1000.0)
        begin = 2_000.0
        end = float(env._total_asset())
        penalty = float(info["concentration_penalty"])
        self.assertAlmostEqual(reward, 100.0 * (end / begin - 1.0 - 0.0015 * penalty))
        self.assertEqual(obs.shape, (21,))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_random_episode_reset_is_seeded_and_validation_is_not_truncated(self):
        train = build_environment(
            fixture(periods=10), config(random_episode_start=True, episode_length=3), training=True
        )
        first, _ = train.reset(seed=23)
        first_day = train.day
        second, _ = train.reset(seed=23)
        self.assertEqual(first_day, train.day)
        self.assertTrue(np.array_equal(first, second))
        train.step(np.zeros(2))
        _, _, terminated, truncated, _ = train.step(np.zeros(2))
        self.assertFalse(terminated)
        self.assertTrue(truncated)

        validation = build_environment(
            fixture(periods=10), config(random_episode_start=True, episode_length=3), training=False
        )
        validation.reset(seed=23)
        self.assertEqual(validation.day, 0)
        validation.step(np.zeros(2))
        _, _, _, truncated, _ = validation.step(np.zeros(2))
        self.assertFalse(truncated)

    def test_random_reset_applies_current_session_turbulence(self):
        frame = fixture(periods=10)
        frame["turbulence"] = 999.0
        env = build_environment(
            frame,
            config(random_episode_start=True, episode_length=3, turbulence_threshold=10.0),
            training=True,
        )
        env.reset(seed=0)
        env.step(np.ones(2))
        self.assertTrue(np.allclose(env.state[3:5], 0.0))
        self.assertEqual(env.trades, 0)

    def test_drl_prediction_exports_complete_validation_memories(self):
        env = build_environment(fixture(periods=6), config())
        account, actions = DRLAgent.DRL_prediction(self.ConstantModel([0.0, 0.0]), env)
        self.assertEqual(len(account), 6)
        self.assertEqual(len(actions), 5)

    def test_v2_requires_previous_close_and_known_indicators(self):
        frame = fixture().drop(columns=["previous_close"])
        with self.assertRaisesRegex(ValueError, "previous_close"):
            build_environment(frame, config())

        cfg = config()
        cfg["tech_indicator_list"] = ["unknown"]
        with self.assertRaisesRegex(ValueError, "transforms"):
            build_environment(fixture(), cfg)


if __name__ == "__main__":
    unittest.main()
