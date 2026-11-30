"""Optimize the placement residual on matched whole-game development outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
from branches import Rollouts, reset
from geometry_fit import FEATURES, GeometryRanker, features


class Population:
    def __init__(self, base, weights, active_only):
        self.active_only = active_only
        self.base = base
        self.weights = weights

    def score(self, worlds, batch, logits):
        raw, _ = features(worlds, batch, logits.shape[1])
        coefficients = self.weights[[w.member for w in worlds]]
        if self.active_only:
            coefficients = (
                coefficients * np.asarray([w.bank >= 0 for w in worlds])[:, None]
            )
        return logits + np.einsum("bcf,bf->bc", self.base.transform(raw), coefficients)


def grade(rows, steps):
    locks = sum(w.locks for w in rows)
    attack = sum(w.attack for w in rows)
    bank = sum(w.bank for w in rows if not w.died and w.bank >= 4)
    survivors = sum(not w.died and w.locks == steps for w in rows)
    broke = sum(w.breaks for w in rows)
    active = sum(not w.died and w.bank >= 0 for w in rows)
    return dict(
        survivors=survivors,
        locks=locks,
        breaks=broke,
        active=active,
        realized=attack,
        ending_bank=bank,
        app=(attack + bank) / locks,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("geometry", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--population", type=int, default=12)
    p.add_argument("--games", type=int, default=6)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--seed", type=int, default=62447)
    p.add_argument("--noise", type=float, default=1.5)
    p.add_argument("--active-only", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        raise ValueError("Output must be fresh")
    pth = args.output.with_suffix(".json")
    if pth.exists():
        raise ValueError("Report must be fresh")
    config = vars(args).copy()
    config["geometry"] = str(args.geometry)
    config["output"] = str(args.output)
    base = GeometryRanker.from_file(args.geometry)
    rng = np.random.default_rng(args.seed)
    mean = base.weights.copy()
    deviation = np.full_like(mean, args.noise)
    policy = Rollouts(args.checkpoint)
    history = []
    for gen in range(args.generations):
        pairs = (args.population - 2) // 2
        noise = rng.normal(size=(pairs, len(mean))) * deviation
        candidates = np.vstack([mean, base.weights, mean + noise, mean - noise])
        seeds = rng.choice(2**31 - 2, size=args.games, replace=False) + 1
        policy.geometry = Population(base, candidates, args.active_only)
        worlds = []
        for member in range(len(candidates)):
            for seed in seeds:
                w = reset(seed, args.steps)
                w.member = member
                worlds.append(w)
        policy.play(worlds, args.steps)
        scores = [
            grade(worlds[i : i + args.games], args.steps)
            for i in range(0, len(worlds), args.games)
        ]
        order = sorted(
            range(len(scores)),
            key=lambda i: (
                scores[i]["survivors"],
                scores[i]["locks"],
                -scores[i]["breaks"],
                scores[i]["active"],
                scores[i]["app"],
            ),
            reverse=True,
        )
        best = candidates[order[: max(2, len(scores) // 4)]]
        mean = 0.3 * mean + 0.7 * best.mean(axis=0)
        deviation = np.maximum(
            args.noise * 0.18, 0.65 * deviation + 0.35 * best.std(axis=0)
        )
        history.append(
            dict(
                gen=gen,
                seeds=seeds.tolist(),
                scores=scores,
                ranking=order,
                updated_mean=mean.tolist(),
                candidates=candidates.tolist(),
            )
        )
        pth.write_text(json.dumps(dict(config=config, history=history)))
        print(gen, "parent", scores[0], "leader", scores[order[0]], flush=True)
    np.savez_compressed(
        args.output,
        features=FEATURES,
        center=base.center,
        scale=base.scale,
        weights=mean,
        metadata=json.dumps(
            dict(
                config=config,
                initial=base.metadata.get("source_checkpoint"),
                active_only=args.active_only,
            )
        ),
    )


if __name__ == "__main__":
    main()
