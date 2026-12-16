"""Safety of paired validation inputs and the training-only actor intercept."""
import sys
import json
from pathlib import Path
from unittest.mock import patch, Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p3_stage2_simple import paired_models
from p3_stage2_runs import execute, matrix
from backtest.data import sha256
from train_model.runner import build_model


def test_model_pair_requires_same_fold_and_training_data(tmp_path):
    for split in ("train", "val"):
        (tmp_path / f"{split}_data.csv").write_bytes(split.encode())
    common = {
        "dataset_name": "fold_1", "seed": 42, "run_type": "pilot",
        "environment": {"env_version": "v2_scale_invariant"},
        "data_hashes": {s + "_csv": sha256(tmp_path / f"{s}_data.csv") for s in ("train", "val")},
    }
    with patch("p3_stage2_simple.read_metadata", side_effect=lambda a: ({}, dict(common, algorithm=a))):
        models = paired_models(["sac", "tqc"], "fold_1", True, tmp_path)
        assert set(models) == {("sac", 42), ("tqc", 42)}
        for paths in (["sac"], ["sac", "sac"], ["ppo", "tqc"]):
            with pytest.raises(ValueError):
                paired_models(paths, "fold_1", True, tmp_path)
        with pytest.raises(ValueError):
            paired_models(["sac", "tqc"], "fold_2", True, tmp_path)
        (tmp_path / "train_data.csv").write_bytes(b"changed")
        with pytest.raises(ValueError):
            paired_models(["sac", "tqc"], "fold_1", True, tmp_path)


@pytest.mark.parametrize("algorithm", ["ppo", "recurrentppo"])
def test_actor_initialization_preserves_trainability(algorithm):
    actor = torch.nn.Linear(4, 48)
    model = Mock()
    model.policy.action_net = actor
    original = actor.bias.detach().clone()
    with patch("train_model.runner.DRLAgent") as agent:
        agent.return_value.get_model.return_value = model
        build_model(algorithm, None, {}, 42, "logs")
        torch.testing.assert_close(actor.bias, original)
        config = {"initial_action_bias": .1}
        build_model(algorithm, None, config, 42, "logs")
        torch.testing.assert_close(actor.bias, torch.full_like(actor.bias, .1))
        assert actor.bias.requires_grad and config["initial_action_bias"] == .1
        assert "initial_action_bias" not in agent.return_value.get_model.call_args.kwargs["model_kwargs"]
        for bad in (True, 1.2, float("nan")):
            with pytest.raises(ValueError):
                build_model(algorithm, None, {"initial_action_bias": bad}, 42, "logs")


def test_matrix_only_plans_24_distinct_jobs():
    base = json.loads((ROOT / "config/train_model_stage2_p3.json").read_text())
    with patch("p3_stage2_runs.validation_inputs", return_value={}), patch("subprocess.run") as run:
        jobs = list(matrix(base))
        run.assert_not_called()
    assert len(jobs) == len({(j["fold"], j["algorithm"], j["seed"]) for j in jobs}) == 24
    assert {j["seed"] for j in jobs} == {42, 2024, 2026}
    assert all(j["requested"] == 100000 for j in jobs)
    base["data"]["val_file"] = "trade_data.csv"
    with pytest.raises(ValueError):
        list(matrix(base))


def test_resume_rechecks_validation_files_without_retraining(tmp_path):
    job = dict(fold="fold_1", algorithm="recurrentppo", seed=42, requested=100000,
               train_sha256="train", val_sha256="val", benchmark_sha256="index", equal_weight_sha256="eq")
    base = {"algorithms": {"recurrentppo": {}}, "environment": {}}
    cell = tmp_path / "fold_1/recurrentppo_42"
    training = cell / "attempt/r/fold_1/run"
    validation = cell / "check/replay"
    for path in (training, validation):
        path.mkdir(parents=True)
    model = cell / "model.zip"
    model.write_bytes(b"fixture")
    cfg = dict(algorithm="recurrentppo", dataset_name="fold_1", run_type="main",
               seed=42, environment={}, model_kwargs={}, requested_timesteps=100000,
               actual_timesteps=100352, data_hashes={"train_csv": "train", "val_csv": "val"})
    (training / "run_manifest.json").write_text(json.dumps(dict(
        status="completed", effective_config=cfg, run_id="run", artifacts={"model_zip": str(model)})))
    (validation / "p3_checks.json").write_text(json.dumps(dict(
        training_run="run", algorithm="recurrentppo", model_sha256=sha256(model), lstm_calls_verified=12)))
    (validation / "metrics.json").write_text('{"strategy":{"sharpe":0.25}}')
    for name in ("actions.csv", "holdings.csv", "account_value.csv"):
        (validation / name).write_text("fixture")
    (validation / "run_manifest.json").write_text(json.dumps(dict(
        status="completed", split="validation", threshold_mode="none", checks={"ledger": True},
        input_sha256=dict(model=sha256(model), data="val", market_index="index", baseline_equal_weight="eq"),
        output_sha256={p.name: sha256(p) for p in validation.iterdir()})))
    with patch("subprocess.run") as run:
        row = execute(job, base, tmp_path)
        assert row["actual"] == 100352 and row["sharpe"] == .25
        (validation / "actions.csv").write_text("changed")
        with pytest.raises(ValueError, match="Validation mismatch"):
            execute(job, base, tmp_path)
        run.assert_not_called()
