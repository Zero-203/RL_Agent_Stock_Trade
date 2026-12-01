"""Verify a trained P3 model against its recorded validation trajectory."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from backtest.data import load_market, write_json
from backtest.runner import replay, run_backtest
from finrl.agents.stablebaselines3.models import DRLAgent
from trading_environment import build_environment
from train_model.runner import load_model_for_inference


def check_lstm(model, config):
    """Trace both prediction paths across two independent four-date episodes."""
    env_cfg = config["environment"]
    previous_state = None
    predict = model.predict
    checks = {}
    for path in ("training_validation", "backtest"):
        for split in ("train_csv", "val_csv"):
            frame = load_market(config["data_paths"][split], env_cfg["tech_indicator_list"],
                                env_cfg["risk_indicator_col"])
            env = build_environment(frame.loc[frame.index < 4], env_cfg)
            calls = 0

            def checked_predict(obs, *, state, episode_start, deterministic):
                nonlocal calls, previous_state
                first = calls == 0
                assert bool(episode_start[0]) == first
                if first:
                    assert state is None
                else:
                    assert state is previous_state
                action, next_state = predict(obs, state=state, episode_start=episode_start,
                                             deterministic=deterministic)
                assert all(np.isfinite(x).all() for x in next_state)
                if first and previous_state is not None:
                    # A reset flag must also discard the previous episode's actual state.
                    fresh_action, fresh_state = predict(obs, state=previous_state,
                                                        episode_start=episode_start, deterministic=True)
                    np.testing.assert_array_equal(fresh_action, action)
                    np.testing.assert_array_equal(fresh_state, next_state)
                previous_state = next_state
                calls += 1
                return action, next_state

            try:
                with patch.object(model, "predict", side_effect=checked_predict):
                    if path == "training_validation":
                        DRLAgent.DRL_prediction(model=model, environment=env, deterministic=True)
                    else:
                        replay(model, env, config["data_contract"]["ordered_tickers"])
                assert calls >= 3
                checks[f"{path}_{split}"] = calls
            finally:
                env.close()
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/p3_validation")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--equal-weight", type=Path)
    args = parser.parse_args()
    run = json.loads(args.manifest.read_text(encoding="utf-8"))
    cfg, files = run["effective_config"], run["artifacts"]
    if run["status"] != "completed" or cfg["algorithm"] not in ("ppo", "recurrentppo"):
        raise ValueError("Expected a completed P3 training run")
    result = run_backtest(files["model_zip"], cfg["data_paths"]["val_csv"], args.output_root,
                          split="validation", device=cfg["device"], benchmark_path=args.benchmark,
                          baselines={"equal_weight": args.equal_weight} if args.equal_weight else None)
    output = Path(result["output"])
    def read(path):
        return pd.read_csv(path, float_precision="round_trip").set_index("date")
    a = read(files["validation_account_value"])["account_value"]
    b = read(output / "account_value.csv")["account_value"]
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-9)
    fills = read(output / "actions.csv").set_index("tic", append=True)["executed_shares"].unstack()
    expected = read(files["validation_actions"])
    pd.testing.assert_index_equal(expected.index, fills.index)
    assert expected.columns.tolist() == fills.columns.tolist()
    np.testing.assert_array_equal(expected, fills)
    checks = {"training_run": run["run_id"], "algorithm": cfg["algorithm"], "dates": len(a),
              "fill_rows": int(fills.size), "max_account_difference": float((a-b).abs().max()),
              "model_sha256": result["input_sha256"]["model"], "validation_replay": str(output)}
    if cfg["algorithm"] == "recurrentppo":
        model = load_model_for_inference(cfg["algorithm"], files["model_zip"], device=cfg["device"])
        checks["lstm_calls_verified"] = check_lstm(model, cfg)
    write_json(output / "p3_checks.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
