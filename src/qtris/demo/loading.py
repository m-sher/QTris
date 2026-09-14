"""Placement checkpoint loading and noise-free demo search settings."""

import tensorflow as tf

from qtris.config import ModelConfig
from qtris.search.placement_mcts import MCTSConfig
from qtris.training._1v1_placement_az import _build_net
from qtris.training.attack_risk import (
    OBJECTIVE,
    load_profile,
    profile_search,
    resolve_checkpoint,
)


def load_placement_checkpoint(
    path, *, sims=None, cpuct=None, leaves=None, four_wide=False, model_config=None
):
    """Restore the model, search configuration, and value scale for one checkpoint."""
    prefix = resolve_checkpoint(path)
    profile = load_profile(prefix)
    names = [name for name, _ in tf.train.list_variables(prefix)]
    has_risk = any("risk_top/" in name for name in names)
    if has_risk != (profile is not None):
        raise ValueError(
            f"Checkpoint critic heads and objective profile disagree: {prefix}"
        )

    settings = {
        "num_simulations": 256,
        "leaves_per_round": 8,
        "gamma": 1.0,
        "w_death": 1.0,
    }
    if profile is not None:
        settings.update(profile_search(profile))
        if profile["objective"] != OBJECTIVE:
            print(
                f"Using {profile['objective']} weights with {OBJECTIVE} search rules.",
                flush=True,
            )
    for key, value in (
        ("num_simulations", sims),
        ("c_puct", cpuct),
        ("leaves_per_round", leaves),
    ):
        if value is not None:
            settings[key] = value
    settings.update(dirichlet_eps=0.0, temp_moves=0)
    if four_wide:
        settings["four_wide"] = True
        if profile is None:
            settings["w_residual"] = 0.15
    cfg = MCTSConfig(**settings)

    m = model_config or ModelConfig()
    net = _build_net(
        1,
        m.piece_dim,
        m.depth,
        m.num_heads,
        m.num_layers,
        m.queue_size,
        attack_risk=has_risk,
    )
    if any(name.startswith("model/") for name in names):
        status = tf.train.Checkpoint(model=net).restore(prefix)
    else:
        status = net.load_weights(prefix)
    status.expect_partial().assert_existing_objects_matched()

    scale_key = "return_scale/.ATTRIBUTES/VARIABLE_VALUE"
    return_scale = (
        float(tf.train.load_variable(prefix, scale_key))
        if profile is None and scale_key in names
        else 1.0
    )
    print(
        f"Loaded {prefix}: {'attack/risk' if has_risk else 'scalar'} critic, "
        f"{cfg.num_simulations} simulations, {cfg.leaves_per_round} leaves per round, "
        f"gamma={cfg.gamma}, return_scale={return_scale:.3f}",
        flush=True,
    )
    return net, cfg, return_scale
