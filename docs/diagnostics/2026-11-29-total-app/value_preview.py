"""Gauge a public preview beam with an attention prior and batched leaf values."""

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import tensorflow as tf
from TetrisEnv.CSurvivalRollout import CSurvivalRollout

from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY, MODEL_ROWS
from qtris.demo.loading import load_placement_checkpoint
from qtris.survival.controller import Controller, Decision
from qtris.survival.experiment import run_episode
from qtris.survival.game import MatchedEnv, PressureLaw, surge_potential
from qtris.survival.legacy_attention import attention_inputs, attention_logits


VISIBLE_DRAWS = 6
ROWS = 40
COLS = np.uint16(1) << np.arange(10, dtype=np.uint16)
DEADLINE = 0.100


@dataclass(frozen=True)
class Frontier:
    boards: np.ndarray
    root: np.ndarray
    draw: np.ndarray
    hold: np.ndarray
    bank: np.ndarray
    combo: np.ndarray
    attack: np.ndarray
    cost: np.ndarray


def visible_stream(position):
    active, _, *visible = position.observation.pieces
    return np.asarray([active, *visible], dtype=np.int64)


def hypothetical_tails(position, samples):
    """Sample unseen draws from the public remainder and independent seven-bags."""
    digest = sha256(b"qtris-value-preview-v1")
    for event in position.history:
        digest.update(np.asarray(event, dtype="<f4").tobytes())
    digest.update(bytes(position.bag_remainders))
    random = Random(digest.digest())
    tails = []
    for _ in range(samples):
        remainder = random.choice(position.bag_remainders)
        pieces = [piece for piece in range(1, 8) if remainder & (1 << (piece - 1))]
        random.shuffle(pieces)
        if len(pieces) < VISIBLE_DRAWS:
            next_bag = list(range(1, 8))
            random.shuffle(next_bag)
            pieces.extend(next_bag)
        tails.append(pieces[:VISIBLE_DRAWS])
    return np.asarray(tails, dtype=np.int64)


def beam_pieces(visible, draw, hold):
    """Pad unused preview slots while verifying every playable piece is known."""
    if np.any(draw + (hold == 0) >= len(visible)):
        raise RuntimeError("Preview beam reached an unrevealed playable piece")
    padded = np.pad(visible, (0, VISIBLE_DRAWS), constant_values=1)
    return np.column_stack(
        (padded[draw], hold, padded[draw[:, None] + np.arange(1, 6)])
    )


def initial_frontier(position, selected):
    candidates = [position.candidates[i] for i in selected]
    empty_hold = position.observation.pieces[1] == 0
    boards = np.stack([candidate.pre_push_board for candidate in candidates])
    return Frontier(
        (boards * COLS).sum(axis=-1, dtype=np.uint16),
        np.asarray(selected, dtype=np.int64),
        np.asarray(
            [1 + (empty_hold and candidate.is_hold) for candidate in candidates]
        ),
        np.asarray([candidate.after.pieces[1] for candidate in candidates]),
        np.asarray([candidate.b2b_bounds[0] for candidate in candidates]),
        np.asarray([int(candidate.after.scalars[1]) for candidate in candidates]),
        np.asarray([candidate.attack_bounds[0] for candidate in candidates]),
        np.asarray([candidate.board_cost for candidate in candidates]),
    )


def tactical_score(boards, banks, attack, cost, initial_bank):
    potential = np.where(banks >= 4, banks, 0) - surge_potential(initial_bank)
    heights = np.where(boards.any(axis=1), ROWS - (boards != 0).argmax(axis=1), 0)
    return attack + potential - 0.035 * cost - 0.45 * np.maximum(heights - 12, 0) ** 2


def expand(engine, visible, frontier, width, gamma, initial_bank):
    batch = engine.enumerate(
        frontier.boards,
        beam_pieces(visible, frontier.draw, frontier.hold),
        frontier.bank,
        frontier.combo,
    )
    parents = np.repeat(np.arange(len(frontier.root)), np.diff(batch.offsets))
    bank, combo, _, attack, died = batch.effects.T
    allowed = np.flatnonzero((died == 0) & (bank >= frontier.bank[parents]))
    parents = parents[allowed]
    boards, bank, combo = batch.boards[allowed], bank[allowed], combo[allowed]
    hold = batch.next_pieces[allowed, 1]
    draw = (
        frontier.draw[parents]
        + 1
        + ((frontier.hold[parents] == 0) & (batch.moves[allowed, 0] != 0))
    )
    root = frontier.root[parents]
    attack = frontier.attack[parents] + gamma * attack[allowed]
    cost = batch.board_cost[allowed]
    score = tactical_score(boards, bank, attack, cost, initial_bank)

    kept = []
    for root_index in np.unique(root):
        group = np.flatnonzero(root == root_index)
        ranked = group[np.argsort(-score[group], kind="stable")]
        seen = set()
        for i in ranked:
            key = boards[i].tobytes(), draw[i], hold[i], bank[i], combo[i]
            if key in seen:
                continue
            seen.add(key)
            kept.append(i)
            if len(seen) == width:
                break
    indices = np.asarray(kept, dtype=np.intp)
    return Frontier(
        *(
            array[indices]
            for array in (boards, root, draw, hold, bank, combo, attack, cost)
        )
    )


def shortlist(position, logits, limit):
    live = [
        i
        for i, candidate in enumerate(position.candidates)
        if candidate.is_keep and not candidate.possibly_dies
    ]
    live.sort(key=lambda i: -logits[i])
    clearing = max(
        live,
        key=lambda i: (
            position.candidates[i].immediate_productive or 0.0,
            position.candidates[i].b2b_bounds[0],
        ),
    )
    geometry = min(live, key=lambda i: position.candidates[i].board_cost)
    return list(dict.fromkeys([*live[: max(1, limit - 2)], clearing, geometry, *live]))[
        :limit
    ]


def value_inputs(frontier, visible, tails):
    samples = len(tails)
    rows = np.repeat(frontier.boards[:, -MODEL_ROWS:], samples, axis=0)
    boards = ((rows[..., None] & COLS) != 0).astype(np.float32)[..., None]
    streams = np.column_stack((np.tile(visible, (samples, 1)), tails))
    draws = streams[:, frontier.draw[:, None] + np.arange(VISIBLE_DRAWS)]
    draws = draws.transpose(1, 0, 2).reshape(-1, VISIBLE_DRAWS)
    pieces = np.column_stack(
        (draws[:, 0], np.repeat(frontier.hold, samples), draws[:, 1:])
    )
    stats = np.column_stack(
        (frontier.bank, frontier.combo, np.zeros(len(frontier.bank)))
    )
    return boards, pieces, np.repeat(stats, samples, axis=0).astype(np.float32)


class ValuePreviewController(Controller):
    """Use a bounded preview beam to rerank exact attention proposals."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.engine = CSurvivalRollout()
        self.samples = args.samples
        self.batch_capacity = args.roots * args.width * args.samples
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.proposals = []
        try:
            with tf.device("/CPU:0"):
                self.network, config, scale = load_placement_checkpoint(
                    args.checkpoint, sims=0
                )
            if not config.risk_gate or config.w_attack <= 0:
                raise ValueError(
                    "Leaf values require a positive attack/risk checkpoint scale"
                )
            self.gamma = config.gamma
            self.value_scale = scale / config.w_attack
            self.executor.submit(
                attention_logits,
                self.network,
                (
                    np.zeros((1, MODEL_ROWS, 10, 1), np.float32),
                    np.ones((1, 7), np.int64),
                    np.zeros((1, 3), np.float32),
                    np.zeros((1, MCTS_CANDIDATE_CAPACITY, 18), np.float32),
                    np.ones((1, MCTS_CANDIDATE_CAPACITY), bool),
                ),
            ).result()
            self.executor.submit(
                self.values,
                np.zeros((self.batch_capacity, MODEL_ROWS, 10, 1), np.float32),
                np.ones((self.batch_capacity, 7), np.int64),
                np.zeros((self.batch_capacity, 3), np.float32),
            ).result()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.executor.shutdown(cancel_futures=True)

    def values(self, boards, pieces, stats):
        size = len(boards)
        data = [
            np.concatenate((a, np.repeat(a[-1:], self.batch_capacity - size, axis=0)))
            for a in (boards, pieces, stats)
        ]
        with tf.device("/CPU:0"):
            values = self.network.state_value(*map(tf.convert_to_tensor, data)).numpy()
        return values[:size, 0] * self.value_scale

    def request(self, deadline, function, *args):
        if perf_counter() >= deadline or (
            self.pending is not None and not self.pending.done()
        ):
            return None
        self.pending = self.executor.submit(function, *args)
        try:
            result = self.pending.result(timeout=max(0.0, deadline - perf_counter()))
        except TimeoutError:
            return None
        return result if perf_counter() < deadline else None

    def plan(self, position, selected, logits, deadline):
        visible = visible_stream(position)
        start_bank = position.observation.b2b
        frontier = initial_frontier(position, selected)
        for ply in range(1, self.args.depth):
            if perf_counter() >= deadline:
                return None
            frontier = expand(
                self.engine,
                visible,
                frontier,
                self.args.width,
                self.gamma**ply,
                start_bank,
            )
            if not len(frontier.root):
                return {}
        if perf_counter() >= deadline:
            return None
        tails = hypothetical_tails(position, self.samples)
        values = self.values(*value_inputs(frontier, visible, tails))
        means = values.reshape(-1, self.samples).mean(axis=1)
        scores = (
            tactical_score(
                frontier.boards,
                frontier.bank,
                frontier.attack,
                frontier.cost,
                start_bank,
            )
            + self.gamma**self.args.depth * self.args.value_weight * means
            + self.args.prior_weight
            * np.clip(logits[frontier.root] - logits[selected[0]], -8, 0)
        )
        result = {}
        for root, score in zip(frontier.root, scores, strict=True):
            if np.isfinite(score):
                result[int(root)] = max(float(score), result.get(int(root), -np.inf))
        return result

    def decide(self, observation):
        start = perf_counter()
        deadline = start + self.args.budget_ms / 1000
        position = self.collect(observation, deadline=deadline)
        chosen, reason = self.select_fallback(position)
        attempted = used = False
        if (
            reason in {"inactive", "keep"}
            and position.coverage_complete
            and not position.observation.pending
            and position.bag_remainders
            and chosen is not None
            and len(position.candidates) <= MCTS_CANDIDATE_CAPACITY
        ):
            attempted = True
            logits = self.request(
                min(deadline, start + self.args.attention_ms / 1000),
                attention_logits,
                self.network,
                attention_inputs(position),
            )
            if logits is None or not np.isfinite(logits).all():
                reason = "attention_fallback"
            else:
                used = True
                selected = shortlist(position, logits, self.args.roots)
                baseline = selected[0]
                chosen = position.candidates[baseline]
                reason = "attention"
                if not self.args.attention_only and len(selected) > 1:
                    scores = self.request(
                        deadline, self.plan, position, selected, logits, deadline
                    )
                    if scores is None:
                        reason = "preview_timeout"
                    elif not scores:
                        reason = "preview_no_plan"
                    else:
                        best = max(scores, key=lambda i: (scores[i], -i))
                        gain = scores[best] - scores.get(baseline, -np.inf)
                        if best == baseline or gain < self.args.margin:
                            reason = "preview_agree"
                        else:
                            chosen = position.candidates[best]
                            reason = "preview_rerank"
                            if self.args.proposals:
                                self.proposals.append(
                                    dict(
                                        board=(position.features.board * COLS)
                                        .sum(axis=1)
                                        .tolist(),
                                        pieces=position.observation.pieces,
                                        bank=position.observation.b2b,
                                        combo=position.observation.combo,
                                        remainder_masks=position.bag_remainders,
                                        move=[chosen.is_hold, *chosen.placement],
                                        keys=chosen.keys,
                                        attention_move=[
                                            position.candidates[baseline].is_hold,
                                            *position.candidates[baseline].placement,
                                        ],
                                        attention_keys=position.candidates[
                                            baseline
                                        ].keys,
                                        gain=gain if np.isfinite(gain) else None,
                                    )
                                )
        if chosen is not None:
            self.commit(position, chosen)
        elapsed = perf_counter() - start
        return Decision(
            chosen,
            reason,
            elapsed * 1000,
            position.coverage_complete,
            elapsed > DEADLINE,
            used,
            attempted,
        )


def check_public_boundary():
    """Check that a hidden draw difference has no effect before the revealing hold."""
    games = [MatchedEnv(seed, PressureLaw(), 2) for seed in (5, 42)]

    class HiddenInput:
        def __array__(self, *_args, **_kwargs):
            raise AssertionError("Read a field outside the public observation")

    positions = [
        Controller().collect(dict(game.public(), hidden_draws=HiddenInput()))
        for game in games
    ]
    if not np.array_equal(*(visible_stream(position) for position in positions)):
        raise AssertionError("The boundary fixture requires identical visible previews")
    if not np.array_equal(*(hypothetical_tails(position, 8) for position in positions)):
        raise AssertionError("Hypothetical tails depend on unrevealed gameplay draws")
    sampled_inputs = []
    for position in positions:
        indices = [
            i
            for i, candidate in enumerate(position.candidates)
            if candidate.keys in {(10,), (1, 10)}
        ]
        if len(indices) != 2:
            raise AssertionError("Expected exact ordinary and empty-hold candidates")
        sampled_inputs.append(
            value_inputs(
                initial_frontier(position, indices),
                visible_stream(position),
                hypothetical_tails(position, 8),
            )
        )
    if not all(np.array_equal(a, b) for a, b in zip(*sampled_inputs, strict=True)):
        raise AssertionError("The hidden reveal influenced the leaf critic inputs")
    new = [game.play((1, 10)).observation["pieces"] for game in games]
    if np.array_equal(*new):
        raise AssertionError(
            "The empty hold should reveal a difference between the bags"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--roots", type=int, default=6)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--prior-weight", type=float, default=0.35)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--budget-ms", type=float, default=92)
    parser.add_argument("--attention-ms", type=float, default=32)
    parser.add_argument("--attention-only", action="store_true")
    parser.add_argument("--proposals", type=Path)
    parser.add_argument("--check-public-boundary", action="store_true")
    args = parser.parse_args()
    if (
        not 2 <= args.depth <= 5
        or min(args.roots, args.width, args.samples, args.steps, args.count) < 1
    ):
        parser.error("Expected depth 2–5 and positive widths, samples and counts")
    if (
        not 0 < args.attention_ms <= args.budget_ms < 100
        or args.roots * args.width * args.samples > 128
    ):
        parser.error(
            "Expected in-deadline budgets and at most 128 leaf sample evaluations"
        )
    if args.check_public_boundary:
        check_public_boundary()
    player = ValuePreviewController(args)
    rows = []
    try:
        for seed in range(args.seed, args.seed + args.count):
            row = run_episode(
                player, MatchedEnv(seed, PressureLaw(), args.steps), args.steps
            )
            timings = row.pop("timings")
            row.update(
                seed=seed, max_ms=max(timings), misses=sum(t > 100 for t in timings)
            )
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2) + "\n")
            if args.proposals:
                with args.proposals.open("a") as output:
                    for proposal in player.proposals:
                        output.write(json.dumps(dict(seed=seed, **proposal)) + "\n")
                player.proposals.clear()
            print(
                seed,
                row["locks"],
                row["realized_plus_cashable_app"],
                row["own_death"],
                row["breaks"],
                row["misses"],
                row["reasons"],
                flush=True,
            )
    finally:
        player.close()


if __name__ == "__main__":
    main()
