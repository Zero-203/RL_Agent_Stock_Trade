"""Stage-2 scale-invariant environment extension for the shared FinRL wrapper."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from trading_environment import AdjustedTradingEnv

_INDICATOR_TRANSFORMS = {
    "macd": "price_ratio",
    "boll_ub": "relative_to_price",
    "boll_lb": "relative_to_price",
    "rsi_30": "rsi",
    "cci_30": "cci",
    "dx_30": "dx",
    "close_30_sma": "relative_price_over_indicator",
    "close_60_sma": "relative_price_over_indicator",
}


class ScaleInvariantTradingEnv(AdjustedTradingEnv):
    """Stage-2 action/reward/observation mapping with the original ledger intact."""

    def __init__(
        self,
        *,
        action_notional_ratio: float,
        concentration_lambda: float,
        observation_clipping: float = 0.25,
        random_episode_start: bool = False,
        episode_length: int | None = None,
        **kwargs,
    ):
        self.action_notional_ratio = float(action_notional_ratio)
        self.concentration_lambda = float(concentration_lambda)
        self.observation_clipping = float(observation_clipping)
        self.random_episode_start = bool(random_episode_start)
        self.episode_length = int(episode_length) if episode_length is not None else None
        self.episode_start_day = 0
        self.episode_steps = 0
        self.last_step_diagnostics = {}
        missing = sorted(set(kwargs["tech_indicator_list"]) - set(_INDICATOR_TRANSFORMS))
        if missing:
            raise ValueError(f"v2 observations do not define transforms for: {', '.join(missing)}")
        super().__init__(**kwargs)
        self._validate_v2_inputs()

    def _validate_v2_inputs(self):
        if not 0 < self.action_notional_ratio <= 1 or not math.isfinite(self.action_notional_ratio):
            raise ValueError("action_notional_ratio must be in (0, 1]")
        if self.concentration_lambda < 0 or not math.isfinite(self.concentration_lambda):
            raise ValueError("concentration_lambda must be non-negative and finite")
        if not 0 < self.observation_clipping <= 1 or not math.isfinite(self.observation_clipping):
            raise ValueError("observation_clipping must be in (0, 1]")
        if self.episode_length is not None and self.episode_length < 2:
            raise ValueError("episode_length must be at least 2")
        missing = sorted(set(self.tech_indicator_list) - set(_INDICATOR_TRANSFORMS))
        if missing:
            raise ValueError(f"v2 observations do not define transforms for: {', '.join(missing)}")
        if "previous_close" not in self.df.columns:
            raise ValueError("v2 observations require previous_close for every ticker/session")
        previous = pd.to_numeric(self.df["previous_close"], errors="raise")
        if (~np.isfinite(previous.to_numpy(dtype=float)) | (previous <= 0)).any():
            raise ValueError("v2 previous_close values must be positive and finite")

    def _total_asset(self):
        prices = np.asarray(self.state[1 : 1 + self.stock_dim], dtype=float)
        positions = np.asarray(self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim], dtype=float)
        return float(self.state[0] + prices @ positions)

    def _portfolio_concentration(self, *, return_value=None):
        prices = np.asarray(self.state[1 : 1 + self.stock_dim], dtype=float)
        positions = np.asarray(self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim], dtype=float)
        value = self._total_asset() if return_value is None else float(return_value)
        weights = prices * positions / value
        equity_weight = float(weights.sum())
        penalty = float(weights @ weights - equity_weight * equity_weight / self.stock_dim)
        return max(0.0, penalty), weights

    def _previous_close_values(self):
        values = self.data["previous_close"]
        if isinstance(values, pd.Series):
            return np.asarray(values.to_numpy(dtype=float), dtype=float)
        return np.asarray([float(values)], dtype=float)

    def _observation(self):
        prices = np.asarray(self.state[1 : 1 + self.stock_dim], dtype=float)
        positions = np.asarray(self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim], dtype=float)
        value = self._total_asset()
        if value <= 0:
            raise FloatingPointError("Cannot normalize an account with non-positive value")
        previous = self._previous_close_values()
        cash_weight = float(self.state[0]) / value
        returns = np.clip(prices / previous - 1.0, -self.observation_clipping, self.observation_clipping)
        weights = prices * positions / value
        features = [np.asarray([cash_weight], dtype=float), returns, weights]
        indicator_start = 1 + 2 * self.stock_dim
        for offset, indicator in enumerate(self.tech_indicator_list):
            start = indicator_start + offset * self.stock_dim
            raw = np.asarray(self.state[start : start + self.stock_dim], dtype=float)
            kind = _INDICATOR_TRANSFORMS[indicator]
            if kind == "price_ratio":
                normalized = raw / prices
            elif kind == "relative_to_price":
                normalized = (raw - prices) / prices
            elif kind == "rsi":
                normalized = raw / 100.0 - 0.5
            elif kind == "cci":
                normalized = np.tanh(raw / 200.0)
            elif kind == "dx":
                normalized = raw / 100.0
            else:
                normalized = prices / raw - 1.0
            features.append(normalized)
        observation = np.concatenate(features).astype(np.float32)
        if observation.shape[0] != self.state_space or not np.isfinite(observation).all():
            raise FloatingPointError("Stage-2 observation is non-finite or has the wrong dimension")
        return observation

    def _reset_memories(self):
        value = self._total_asset()
        self.asset_memory = [value]
        self.rewards_memory = []
        self.actions_memory = []
        self.state_memory = []
        self.date_memory = [self._get_date()]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._seed(seed)
        day_count = len(self.df.index.unique())
        if self.random_episode_start and day_count > 1:
            requested_length = self.episode_length or day_count
            max_steps = min(int(requested_length) - 1, day_count - 1)
            latest = max(0, day_count - 1 - max_steps)
            self.day = int(self.np_random.integers(0, latest + 1))
        else:
            self.day = 0
        self.episode_start_day = self.day
        self.episode_steps = 0
        self.data = self.df.loc[self.day, :]
        self.state = self._initiate_state()
        if self.turbulence_threshold is None:
            self.turbulence = 0
        else:
            turbulence = self.data[self.risk_indicator_col]
            self.turbulence = float(turbulence.iloc[0] if isinstance(turbulence, pd.Series) else turbulence)
        self.cost = 0
        self.trades = 0
        self.terminal = False
        self.last_step_diagnostics = {}
        self._reset_memories()
        self.episode += 1
        return self._observation(), {}

    def action_to_shares(self, actions):
        """Map one policy action vector to requested Stage-2 simulated units."""
        return self._requested_shares(actions, self._total_asset())

    def _requested_shares(self, actions, begin_total_asset):
        action = np.asarray(actions, dtype=float).reshape(-1)
        if action.shape != (self.stock_dim,) or not np.isfinite(action).all():
            raise ValueError("Actions must be a finite vector matching stock_dim")
        if ((action < -1.0) | (action > 1.0)).any():
            raise ValueError("Actions must be within [-1, 1]")
        prices = np.asarray(self.state[1 : 1 + self.stock_dim], dtype=float)
        notional = action * self.action_notional_ratio * begin_total_asset
        requested = np.trunc(notional / prices).astype(np.int64)
        if self.turbulence_threshold is not None and self.turbulence >= self.turbulence_threshold:
            positions = np.asarray(self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim], dtype=int)
            requested = -positions
        return requested

    def step(self, actions):
        if self.terminal or self.day >= len(self.df.index.unique()) - 1:
            self.terminal = True
            return self._observation(), 0.0, True, False, dict(self.last_step_diagnostics)

        begin_total_asset = self._total_asset()
        if begin_total_asset <= 0:
            raise FloatingPointError("Cannot trade a non-positive account value")
        requested = self._requested_shares(actions, begin_total_asset)
        prices = np.asarray(self.state[1 : 1 + self.stock_dim], dtype=float)
        sell_index = sorted(np.flatnonzero(requested < 0), key=lambda i: (requested[i], i))
        buy_index = sorted(
            np.flatnonzero(requested > 0),
            key=lambda i: (-(float(requested[i]) * prices[i]), i),
        )
        executed = np.zeros(self.stock_dim, dtype=int)
        for index in sell_index:
            executed[index] = int(-self._sell_stock(index, int(requested[index])))
        for index in buy_index:
            executed[index] = int(self._buy_stock(index, int(requested[index])))
        self.actions_memory.append(executed)

        self.day += 1
        self.episode_steps += 1
        self.data = self.df.loc[self.day, :]
        if self.turbulence_threshold is not None:
            turbulence = self.data[self.risk_indicator_col]
            self.turbulence = float(turbulence.iloc[0] if isinstance(turbulence, pd.Series) else turbulence)
        self.state = self._update_state()
        end_total_asset = self._total_asset()
        concentration_penalty, weights = self._portfolio_concentration(return_value=end_total_asset)
        pnl_return = float(end_total_asset / begin_total_asset - 1.0)
        reward = float(100.0 * (pnl_return - self.concentration_lambda * concentration_penalty))

        day_count = len(self.df.index.unique())
        max_steps = day_count - 1 - self.episode_start_day
        if self.episode_length is not None:
            max_steps = min(max_steps, self.episode_length - 1)
        truncated = self.episode_steps >= max_steps and self.day < day_count - 1
        # Match FinRL's validation timing: transition onto the last row, let the
        # caller export memories, then report termination on the next step.
        terminated = False
        self.terminal = bool(truncated)
        self.asset_memory.append(end_total_asset)
        self.date_memory.append(self._get_date())
        self.rewards_memory.append(reward)
        self.state_memory.append(self.state)
        self.reward = reward
        self.last_step_diagnostics = {
            "pnl_return": pnl_return,
            "concentration_penalty": concentration_penalty,
            "equity_weight": float(weights.sum()),
            "requested_shares": requested.astype(float).tolist(),
            "executed_shares": executed.astype(float).tolist(),
        }
        return self._observation(), reward, terminated, truncated, dict(self.last_step_diagnostics)
