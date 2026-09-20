import sys
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from qtris.cli.demo import main as demo_main
from qtris.config import TRAINING_CHECKPOINT_DIR, ModelConfig
from qtris.demo.loading import load_placement_checkpoint
from qtris.search.cmcts import RISK_HORIZON
from qtris.search.placement_mcts import PlacementMCTS
from qtris.training._1v1_placement_az import _build_net
from qtris.training.attack_risk import attack_risk_config, save_profile


@pytest.fixture
def model_config():
    return ModelConfig(depth=16, num_heads=2, num_layers=1)


def _save(path, model_config, risk, weights_only=False):
    m = model_config
    net = _build_net(
        1,
        m.piece_dim,
        m.depth,
        m.num_heads,
        m.num_layers,
        m.queue_size,
        attack_risk=risk,
    )
    for weight in net.weights:
        weight.assign(weight + 0.02)
    net.value_top.bias.assign([2.0])
    prefix = str(path / "ckpt")
    if weights_only:
        path.mkdir(parents=True)
        net.save_weights(prefix)
    else:
        prefix = tf.train.Checkpoint(model=net, return_scale=tf.Variable(3.0)).save(
            prefix
        )
    return net, prefix


@pytest.mark.parametrize("risk", [False, True])
@pytest.mark.parametrize("weights_only", [False, True])
def test_checkpoint_restores_heads_profile_and_scale(
    tmp_path, model_config, risk, weights_only
):
    source, prefix = _save(tmp_path / "model", model_config, risk, weights_only)
    cfg = attack_risk_config(
        num_simulations=80,
        leaves_per_round=5,
        c_puct=2.2,
        gamma=0.93,
        risk_threshold=0.15,
        fpu=0.2,
        q_norm=False,
        vloss=0.75,
    )
    if risk:
        save_profile(prefix + ".objective.json", cfg)
    net, search, scale = load_placement_checkpoint(
        prefix if weights_only else Path(prefix).parent, model_config=model_config
    )
    assert net.risk_horizon == (RISK_HORIZON if risk else 0)
    assert len(net.weights) == len(source.weights)
    for expected, actual in zip(source.weights, net.weights):
        np.testing.assert_array_equal(expected, actual)
    assert float(net.value_top.activation(tf.constant(2.0))) == pytest.approx(
        2.0 if risk else np.tanh(2.0)
    )
    assert scale == (1.0 if risk or weights_only else 3.0)
    assert search.dirichlet_eps == search.temp_moves == 0
    if risk:
        assert search == replace(cfg, dirichlet_eps=0.0, temp_moves=0)
    else:
        assert search.num_simulations == 256
        assert search.leaves_per_round == 8
        assert search.c_puct == 1.5
        assert search.gamma == search.w_death == 1.0
        assert not search.risk_gate


@pytest.mark.parametrize("risk", [False, True])
def test_checkpoint_rejects_mismatched_profile(tmp_path, model_config, risk):
    _, prefix = _save(tmp_path / "model", model_config, risk)
    if not risk:
        save_profile(prefix + ".objective.json", attack_risk_config())
    with pytest.raises(ValueError, match="disagree"):
        load_placement_checkpoint(prefix, model_config=model_config)


@pytest.mark.parametrize("risk", [False, True])
def test_demo_overrides_keep_the_checkpoint_objective(tmp_path, model_config, risk):
    _, prefix = _save(tmp_path / "model", model_config, risk)
    if risk:
        save_profile(Path(prefix).parent / "objective.json", attack_risk_config())
    _, cfg, _ = load_placement_checkpoint(
        prefix,
        sims=32,
        cpuct=2.0,
        leaves=2,
        four_wide=True,
        model_config=model_config,
    )
    assert cfg.num_simulations == 32 and cfg.c_puct == 2.0
    assert cfg.leaves_per_round == 2 and cfg.four_wide
    assert cfg.risk_gate == risk
    assert cfg.w_residual == (0.0 if risk else 0.15)
    if risk:
        assert cfg.gamma == 0.97
        assert cfg.w_attack == 0.006
        assert all(
            getattr(cfg, key) == 0.0
            for key in (
                "w_death",
                "w_b2b",
                "w_height",
                "w_bumpiness",
                "w_holes",
                "w_plain",
            )
        )


def test_demo_rejects_unsupported_objective(tmp_path, model_config):
    _, prefix = _save(tmp_path / "model", model_config, True)
    path = Path(prefix + ".objective.json")
    profile = save_profile(path, attack_risk_config())
    profile["objective"] = "unsupported"
    original = json.dumps(profile)
    path.write_text(original)
    with pytest.raises(ValueError, match="Unsupported objective profile"):
        load_placement_checkpoint(prefix, model_config=model_config)
    assert path.read_text() == original


def test_demo_defaults_to_training_checkpoint(monkeypatch):
    captured = []
    monkeypatch.setattr("qtris.demo.placement.main", captured.append)
    monkeypatch.setattr(sys, "argv", ["demo"])
    demo_main()
    assert captured[0].checkpoint == Path(TRAINING_CHECKPOINT_DIR)


@pytest.mark.parametrize("mode", ["single", "1v1"])
def test_demo_cli_defers_search_defaults_to_checkpoint(monkeypatch, mode):
    captured = []
    module = "placement" if mode == "single" else "placement_1v1"
    monkeypatch.setattr(f"qtris.demo.{module}.main", captured.append)
    monkeypatch.setattr(
        sys,
        "argv",
        ["demo", "--mode", mode, "--checkpoint", "model", "--opponent", "opp"],
    )
    demo_main()
    args = captured[0]
    assert args.num_simulations is args.c_puct is args.leaves_per_round is None
    assert args.max_game_steps == 512


@pytest.mark.parametrize("simulations", [None, 0])
def test_solo_demo_plays_checkpoint_through_cli(
    tmp_path, monkeypatch, model_config, simulations
):
    from qtris.demo import placement as demo

    _, prefix = _save(tmp_path / "model", model_config, True)
    cfg = attack_risk_config(num_simulations=256, leaves_per_round=8)
    save_profile(prefix + ".objective.json", cfg)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(demo, "ModelConfig", lambda: model_config)
    monkeypatch.setattr(demo, "confirm_save", lambda *args: False)
    monkeypatch.setattr(demo, "run_replay", lambda *args: None)
    engines, results, envs = [], [], []
    real_env = demo.PyTetrisEnv

    def make_env(**kwargs):
        assert kwargs["seed"] == 17
        env = real_env(**kwargs)
        envs.append(env)
        return env

    class RecordingMCTS(PlacementMCTS):
        def __init__(self, net, cfg):
            super().__init__(net, cfg)
            engines.append(self)

        def search(self, real_envs, return_scale, temperatures):
            assert return_scale == 1.0 and temperatures == 0.0
            result = super().search(real_envs, return_scale, temperatures)
            results.extend(result)
            return result

    monkeypatch.setattr(demo, "PlacementMCTS", RecordingMCTS)
    monkeypatch.setattr(demo, "PyTetrisEnv", make_env)
    argv = [
        "demo",
        "--checkpoint",
        str(Path(prefix).parent),
        "--max-game-steps",
        "2",
        "--seed",
        "17",
        "--garbage-chance",
        "0",
    ]
    if simulations is not None:
        argv.extend(["--num-simulations", str(simulations)])
    monkeypatch.setattr(sys, "argv", argv)
    try:
        demo_main()
    finally:
        demo.pygame.quit()
    assert envs[0]._max_holes == 50
    assert envs[0]._garbage_push_delay == 1
    assert envs[0]._queue_size == 5 and envs[0]._seed == 18
    assert envs[0]._step_num == 2
    if simulations == 0:
        assert not engines
    else:
        assert engines[0].cfg == replace(cfg, dirichlet_eps=0.0, temp_moves=0)
        assert len(results) == 2
        for result in results:
            assert not result["dead"]
            assert result["completed_simulations"] == 256
            assert result["gate_mask"][result["slot"]]
            assert result["risk_prediction"].shape[-1] == RISK_HORIZON
