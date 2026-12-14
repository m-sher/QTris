"""Fit a public state-value correction to discounted returns from hybrid play."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fallback_return_prior import geometry
from pc_patterns.chain_audit import PIECES


def features(cells, pieces, counters):
    boards = cells[..., 0]
    shape = geometry(boards)
    stock = shape[:, 0]
    height = shape[:, 1]
    bank, combo = counters[:, :2].T
    mature = bank >= 4
    supply = pieces == PIECES.index("T")
    ts = supply.sum(axis=1)
    return np.column_stack(
        (
            shape,
            np.maximum(stock - 20, 0),
            np.maximum(stock - 40, 0),
            np.maximum(height - 5, 0),
            stock == 0,
            stock <= 8,
            stock % 10,
            bank < 0,
            mature,
            np.minimum(bank, 4),
            combo >= 0,
            np.clip(combo, 0, 4),
            (stock == 0) * mature,
            supply,
            ts,
            ts * shape[:, 5],
            ts * (combo >= 0),
        )
    )


def design(features, mean, scale):
    z = np.clip((features - mean) / scale, -5, 5)
    return np.column_stack((np.ones(len(z)), z))


class LeafCorrection:
    def __init__(self, artifact):
        self.mean, self.scale, self.weights = (
            np.asarray(artifact[k]) for k in ("mean", "scale", "weights")
        )
        self.bounds = artifact["bounds"]

    def wrap(self, evaluate):
        def adjusted(boards, pieces, counters, moves, masks):
            logits, values, risks = evaluate(boards, pieces, counters, moves, masks)
            feat = features(boards, pieces, counters)
            delta = np.clip(
                design(feat, self.mean, self.scale) @ self.weights, *self.bounds
            )
            return logits, values + delta.astype(values.dtype), risks

        return adjusted


def state_arrays(game):
    trace = game["trajectory"]
    boards = np.array([[0] * 40, *(s["board"] for s in trace)], np.uint16)
    cells = ((boards[:, -24:, None] >> np.arange(10)) & 1)[..., None].astype(np.float32)
    pieces = np.asarray(
        [trace[0]["pieces_before"], *(s["pieces_after"] for s in trace)], np.int64
    )
    counters = np.array(
        [[-1, -1, 0], *([*s["effect"][:2], 0] for s in trace)], np.float32
    )
    banks = counters[:, 0]
    rewards = [s["effect"][3] for s in trace] + np.diff(np.where(banks >= 4, banks, 0))
    assert not game["own_death"] and not game["censored"] and not game["breaks"]
    assert (
        rewards.sum()
        == game["realized_attack"] + game["cashable_terminal_surge_potential"]
    )
    return cells, pieces, counters, rewards


def collect(model, game, h, gamma, reward_scale):
    cells, pieces, counters, rewards = state_arrays(game)
    x = features(cells, pieces, counters)

    def value(i):
        batch = slice(i, i + 64)
        return (
            model.state_value(cells[batch], pieces[batch], counters[batch])
            .numpy()
            .reshape(-1)
        )

    base = np.concatenate([value(i) for i in range(0, len(x), 64)])
    r = np.lib.stride_tricks.sliding_window_view(rewards, h) @ (
        reward_scale * gamma ** np.arange(h)
    )
    y = r + gamma**h * base[h:] - base[:-h]
    fallback = [
        s.get("decision_reason") == "anytime_mcts" for s in game["trajectory"][: len(y)]
    ]
    return x[:-h], x[h:], y, np.full(len(y), game["seed"]), np.asarray(fallback)


def main():
    import tensorflow as tf
    from public_mcts_review import verify
    from pc_patterns.chain_audit import shapes_and_kicks
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.training.attack_risk import resolve_checkpoint

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--validation-seeds", required=True, type=int, nargs="+")
    p.add_argument("--horizon", type=int, default=24)
    args = p.parse_args()
    prefix = resolve_checkpoint(args.checkpoint)
    hashes = checkpoint_hashes(prefix)
    sources = [json.loads(p.read_bytes()) for p in args.traces]
    assert all(
        s["total_attack_credit"] and s["checkpoint_sha256"] == hashes for s in sources
    )
    games = [g for s in sources for g in s["episodes"]]
    assert len({g["seed"] for g in games}) == len(games)
    rules = shapes_and_kicks()
    for g in games:
        verify(g, rules)
    with tf.device("/GPU:0"):
        model, cfg, scale = load_placement_checkpoint(prefix)
        h = args.horizon
        disc = cfg.gamma**h
        x, future, y, seeds, fallback = map(
            np.concatenate,
            zip(
                *(collect(model, g, h, cfg.gamma, cfg.w_attack / scale) for g in games)
            ),
        )
    valid = np.isin(seeds, args.validation_seeds)
    assert set(seeds[valid]) == set(args.validation_seeds) and np.any(~valid)
    train = ~valid
    mean = x[train].mean(axis=0)
    std = x[train].std(axis=0).clip(0.25, None)
    phi = design(x, mean, std)
    later = design(future, mean, std)
    design_diff = phi - disc * later
    ridge = len(y[train]) * 0.04 * np.eye(phi.shape[1])
    ridge[0, 0] = 0
    a = design_diff[train]
    w = np.linalg.solve(a.T @ a + ridge, a.T @ y[train])
    bounds = np.quantile(phi[train] @ w, [0.005, 0.995])
    prediction = np.clip(phi @ w, *bounds) - disc * np.clip(later @ w, *bounds)
    bias = y[train].mean()

    def errors(mask):
        return {
            k: float(np.sqrt(np.mean(e[mask] ** 2)))
            for k, e in [
                ("parent", y),
                ("constant", y - bias),
                ("adjusted", y - prediction),
            ]
        }

    metrics = {
        k: errors(mask)
        for k, mask in [
            ("train", train),
            ("validation", valid),
            ("validation_fallback", valid & fallback),
        ]
    }
    artifact = dict(
        method="discounted hybrid Bellman residual on public board and visible supply",
        horizon=h,
        gamma=cfg.gamma,
        reward_scale=cfg.w_attack / scale,
        checkpoint_sha256=hashes,
        source_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in args.traces},
        train_seeds=sorted(map(int, set(seeds[train]))),
        validation_seeds=args.validation_seeds,
        roots=len(y),
        mean=mean.tolist(),
        scale=std.tolist(),
        weights=w.tolist(),
        bounds=bounds.tolist(),
        metrics=metrics,
    )
    with args.output.open("x") as f:
        json.dump(artifact, f, indent=2)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
