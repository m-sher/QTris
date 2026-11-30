"""Compare forced first moves under the same public attention continuation."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf
from TetrisEnv.TetrioRandom import TetrioRNG
from TetrisEnv.CSurvivalRollout import CSurvivalRollout
from qtris.demo.loading import load_placement_checkpoint


@dataclass
class World:
    board: np.ndarray
    pieces: np.ndarray
    bank: int
    combo: int
    tail: np.ndarray
    offset: int = 0
    locks: int = 0
    attack: int = 0
    breaks: int = 0
    paid_combos: int = 0
    pcs: int = 0
    died: bool = False

    def play(self, batch, action):
        old_bank, old_combo = self.bank, self.combo
        self.bank, self.combo, lines, attack, died = map(int, batch.effects[action])
        self.board = batch.boards[action]
        self.pieces = batch.next_pieces[action].astype(np.int64, copy=True)
        missing = self.pieces == -1
        count = int(missing.sum())
        self.pieces[missing] = self.tail[self.offset : self.offset + count]
        self.offset += count
        self.locks += 1
        self.died = bool(died)
        self.attack += attack
        self.breaks += int(old_bank >= 0 and self.bank < 0)
        self.pcs += int(lines > 0 and not np.any(self.board))
        if self.bank > old_bank and old_combo > 0 and attack:
            base = (4 * attack + 3 + old_combo) // (4 + old_combo)
            if (
                old_bank < 0
                and lines == 1
                and attack == int(np.log1p(1.25 * old_combo))
            ):
                base = 0
            self.paid_combos += int(attack > base)

    def summary(self):
        return dict(
            locks=self.locks,
            attack=self.attack,
            bank=self.bank,
            breaks=self.breaks,
            died=self.died,
            pcs=self.pcs,
            paid_combos=self.paid_combos,
            occupied=int(sum(int(row).bit_count() for row in self.board)),
        )


def supply(seed, n):
    rng = TetrioRNG(int(seed))
    return np.array(
        [piece.value for _ in range((n + 6) // 7) for piece in rng.next_bag()], np.int64
    )[:n]


def reset(seed, horizon):
    bag = supply(seed, horizon + 9)
    return World(np.zeros(40, np.uint16), np.r_[bag[0], 0, bag[1:6]], -1, -1, bag[6:])


def visible_inputs(worlds, batch):
    sizes = np.diff(batch.offsets)
    width = 128
    boards = np.stack([world.board[-24:] for world in worlds])
    boards = ((boards[..., None] >> np.arange(10)) & 1).astype(np.float32)[..., None]
    pieces = np.stack([world.pieces for world in worlds])
    state = np.array([[world.bank, world.combo, 0] for world in worlds], np.float32)
    rows = np.repeat(np.arange(len(worlds)), sizes)
    slots = np.arange(len(batch.moves)) - batch.offsets[rows]
    visible = slots < width
    idx = rows[visible], slots[visible]
    hold, rot, x, y, spin = batch.moves[visible].T.astype(int)
    available = pieces[idx[0]]
    piece = np.where(
        hold,
        np.where(available[:, 1], available[:, 1], available[:, 2]),
        available[:, 0],
    )
    feats = np.zeros((len(worlds), width, 18), np.float32)
    mask = np.zeros((len(worlds), width), bool)
    feats[*idx, piece - 1] = 1
    feats[*idx, rot + 7] = 1
    feats[*idx, 11] = x / 9
    feats[*idx, 12] = np.clip((y - 16) / 23, 0, 1)
    feats[*idx, 13 + spin] = 1
    feats[*idx, 17] = hold
    mask[idx] = True
    return boards, pieces, state, feats, mask


class Rollouts:
    def __init__(self, checkpoint, guard=False, geometry=None):
        self.geometry = geometry
        self.guard = guard
        self.guard_choices = 0
        self.engine = CSurvivalRollout(max_holes=50)
        self.model, _, _ = load_placement_checkpoint(checkpoint, sims=0)

    def tensors(self, inputs):
        size = len(inputs[0])
        padded = 1 << (size - 1).bit_length()
        tensors = tuple(
            tf.convert_to_tensor(
                np.concatenate((a, np.repeat(a[-1:], padded - size, axis=0)))
                if size != padded
                else a
            )
            for a in inputs
        )
        return tensors

    def logits(self, inputs):
        return self.model.policy_value(self.tensors(inputs))[0].numpy()[
            : len(inputs[0])
        ]

    def decide(self, worlds, force=None):
        batch = self.engine.enumerate(
            np.stack([w.board for w in worlds]),
            np.stack([w.pieces for w in worlds]),
            np.asarray([w.bank for w in worlds]),
            np.asarray([w.combo for w in worlds]),
        )
        inputs = visible_inputs(worlds, batch)
        if self.guard:
            scores, _, forecasts = self.model.policy_attack_risk(self.tensors(inputs))
            logits = scores.numpy()
            risks = forecasts[:, :, -1].numpy()
        else:
            logits = self.logits(inputs)
        if self.geometry is not None:
            logits = self.geometry.score(worlds, batch, logits)
        actions = []
        for i, w in enumerate(worlds):
            start, stop = batch.offsets[i : i + 2]
            if stop == start:
                raise RuntimeError("Native rollout reached an empty action set")
            bank, _, _, attack, died = batch.effects[start:stop].T
            valid = (died == 0) & (bank >= w.bank)
            rescue = not valid.any()
            if rescue:
                valid = died == 0
                if not valid.any():
                    valid = np.ones_like(valid)
            if self.guard and not rescue and stop - start <= 128:
                risk = risks[i, : stop - start]
                best = risk[valid].min()
                prior_choice = np.argmax(
                    np.where(valid, logits[i, : stop - start], -np.inf)
                )
                limit = max(0.10, best + 0.05)
                self.guard_choices += int(risk[prior_choice] > limit)
                valid = valid & (risk <= limit)
            if rescue or stop - start > 128:
                candidates = np.flatnonzero(valid)
                earned = np.where(bank > w.bank, attack, 0)
                priority = np.lexsort(
                    (
                        candidates,
                        batch.board_cost[start:stop][valid],
                        -earned[valid],
                        -bank[valid],
                        died[valid],
                    )
                )
                selected = candidates[priority[0]]
            else:
                selected = np.argmax(
                    np.where(valid, logits[i, : stop - start], -np.inf)
                )
            if force is not None and force[i] is not None:
                match = np.flatnonzero(
                    np.all(batch.moves[start:stop] == force[i], axis=1) & valid
                )
                if len(match) != 1:
                    raise ValueError(
                        f"Forced move unavailable: {force[i]} / {w.pieces}"
                    )
                selected = match[0]
            actions.append(int(start + selected))
        return batch, actions

    def play(self, worlds, horizon, force=None):
        for step in range(horizon):
            living = [i for i, w in enumerate(worlds) if not w.died]
            if not living:
                break
            live = [worlds[i] for i in living]
            forced = (
                [force[i] for i in living] if force is not None and step == 0 else None
            )
            batch, chosen = self.decide(live, forced)
            for w, idx in zip(live, chosen):
                w.play(batch, idx)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", default="checkpoints/1v1_placement_az/ckpt-1325")
    p.add_argument("--seed", type=int, default=32000)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--steps", type=int, default=192)
    args = p.parse_args()
    model = Rollouts(args.checkpoint)
    worlds = [reset(args.seed + i, args.steps) for i in range(args.games)]
    start = perf_counter()
    model.play(worlds, args.steps)
    result = dict(
        seconds=perf_counter() - start, episodes=[w.summary() for w in worlds]
    )
    args.output.write_text(json.dumps(result, indent=2))
    print(result)
