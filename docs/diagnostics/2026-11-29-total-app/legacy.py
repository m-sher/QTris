"""Evaluate a frozen placement attention policy through public survival admission."""

import argparse
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import tensorflow as tf
from qtris.demo.loading import load_placement_checkpoint
from qtris.data.placement_features import encode_placement_features
from qtris.survival.controller import Controller, Decision
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.experiment import run_episode


class Legacy(Controller):
    def __init__(self, path, bonus=0):
        super().__init__()
        self.bonus = bonus
        self.net, _, _ = load_placement_checkpoint(path)
        self.predict(
            np.zeros((24, 10), bool),
            np.ones(7, np.int64),
            np.zeros(3, np.float32),
            np.zeros((1, 128, 18), np.float32),
            np.ones((1, 128), bool),
        )

    def predict(self, board, pieces, stats, descriptors, mask):
        return self.net.policy_value(
            (
                tf.constant(board[None, ..., None], tf.float32),
                tf.constant(pieces[None], tf.int64),
                tf.constant(stats[None], tf.float32),
                tf.constant(descriptors),
                tf.constant(mask),
            )
        )[0].numpy()[0]

    def decide(self, observation):
        t = perf_counter()
        pos = self.collect(observation, deadline=t + 0.095)
        choice, reason = self.select_fallback(pos)
        used = False
        if (
            reason in ("inactive", "keep")
            and pos.coverage_complete
            and len(pos.candidates) <= 128
        ):
            o = pos.observation
            placements = np.zeros((1, 128, 18), np.float32)
            mask = np.zeros((1, 128), bool)
            for i, c in enumerate(pos.candidates):
                piece = (o.pieces[1] or o.pieces[2]) if c.is_hold else o.pieces[0]
                placements[0, i] = encode_placement_features(
                    piece, *c.placement, c.is_hold, 39
                )
                mask[0, i] = True
            logits = self.predict(
                o.board,
                np.array(o.pieces),
                np.array([o.b2b, o.combo, o.pending]),
                placements,
                mask,
            )
            eligible = [
                (i, c)
                for i, c in enumerate(pos.candidates)
                if c.is_keep and not c.certainly_dies
            ]
            _, choice = min(
                eligible,
                key=lambda ic: (
                    ic[1].possibly_dies,
                    -logits[ic[0]] - self.bonus * (ic[1].b2b_bounds[0] > o.b2b),
                    len(ic[1].keys),
                    ic[1].keys,
                ),
            )
            used = True
        if choice is not None:
            self.commit(pos, choice)
        elapsed = (perf_counter() - t) * 1000
        return Decision(
            choice, reason, elapsed, pos.coverage_complete, elapsed > 100, used, used
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=32000)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--bonus", type=float, default=0.0)
    args = p.parse_args()
    player = Legacy(args.checkpoint, args.bonus)
    rows = []
    for seed in range(args.seed, args.seed + args.count):
        game = MatchedEnv(seed, PressureLaw(), args.steps)
        row = run_episode(player, game, args.steps)
        latency = row.pop("timings")
        row.update(seed=seed, max_ms=max(latency), misses=sum(t > 100 for t in latency))
        rows.append(row)
        print(
            seed,
            row["locks"],
            row["own_death"],
            row["productive_attack"],
            row["bank_path"][-1:],
            row["breaks"],
            row["max_ms"],
            flush=True,
        )
    args.output.write_text(json.dumps(rows, indent=2))
