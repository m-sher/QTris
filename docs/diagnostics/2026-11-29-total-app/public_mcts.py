"""Gauge CPU MCTS with one public-history determinization per zero-garbage root."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from TetrisEnv import PieceType, RotationSystem

from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY, MODEL_ROWS
from qtris.demo.loading import load_placement_checkpoint
from qtris.search.placement_mcts import PlacementMCTS
from qtris.survival.controller import Controller, Decision
from qtris.survival.game import MatchedEnv, PressureLaw, serialize, surge_potential


BOARD_ROWS = 40
DEADLINE_MS = 100


def public_root(position, max_holes):
    """Construct a CMCTS input from the reconstructed board and a hypothetical bag."""
    if not position.features.known.all() or position.observation.pending:
        raise ValueError("Public MCTS requires a known zero-pending board")
    if not position.bag_remainders:
        raise ValueError("No bag remainder is compatible with the public history")
    digest = sha256(b"qtris-public-mcts-determinization-v1")
    for event in position.history:
        digest.update(np.asarray(event, dtype="<f4").tobytes())
    digest.update(bytes(position.bag_remainders))
    rng = Random(digest.digest())
    remainder = rng.choice(position.bag_remainders)
    upcoming = [PieceType(i) for i in range(1, 8) if remainder & (1 << (i - 1))]
    rng.shuffle(upcoming)

    observation = position.observation
    active, hold, *preview = map(PieceType, observation.pieces)
    return SimpleNamespace(
        _board=position.features.board,
        _active_piece=SimpleNamespace(piece_type=active),
        _hold_piece=hold,
        _queue=preview,
        _next_bag=upcoming,
        _tetrio_rng=SimpleNamespace(_t=rng.randrange(1, 2_147_483_647)),
        _scorer=SimpleNamespace(_b2b=observation.b2b, _combo=observation.combo),
        _garbage_queue=[],
        _queue_size=len(preview),
        _garbage_push_delay=1,
        _max_holes=max_holes,
        _max_len=15,
    )


def orientation_footprints():
    orientations = RotationSystem().orientations
    footprints = {}
    for value in range(1, 8):
        for rot, cells in enumerate(orientations[PieceType(value)]):
            origin = cells.min(axis=0)
            shape = tuple(sorted(map(tuple, (cells - origin).tolist())))
            footprints[value, rot] = int(origin[0]), shape
    return footprints


def placement_key(pieces, descriptor, footprints):
    hold, rotation, column, row, spin = descriptor
    piece = (pieces[1] or pieces[2]) if hold else pieces[0]
    offset, shape = footprints[piece, rotation]
    return hold, column, row + offset, shape, spin


def rank_matches(position, searched, footprints):
    """Rank live controller keeps by mapped native visits and root policy mass."""
    if searched["dead"]:
        return None
    pieces = position.observation.pieces
    admitted = {}
    for candidate in position.candidates:
        if candidate.is_keep and not candidate.possibly_dies:
            descriptor = candidate.is_hold, *candidate.placement
            admitted.setdefault(
                placement_key(pieces, descriptor, footprints), candidate
            )

    features = searched["cand_placements"]
    scores = {}
    for slot in np.flatnonzero(searched["cand_mask"]):
        visits, probability = (
            float(searched["counts"][slot]),
            float(searched["pi"][slot]),
        )
        if visits <= 0 and probability <= 0:
            continue
        row = features[slot]
        if slot == searched["slot"]:
            descriptor = searched["descriptor"]
        elif row[12] > 0:
            descriptor = (
                int(row[17]),
                int(row[7:11].argmax()),
                round(float(row[11]) * 9),
                BOARD_ROWS - MODEL_ROWS + round(float(row[12]) * (MODEL_ROWS - 1)),
                int(row[13:17].argmax()),
            )
        else:
            continue
        key = placement_key(pieces, descriptor, footprints)
        if key in admitted:
            previous_visits, previous_probability = scores.get(key, (0.0, 0.0))
            scores[key] = previous_visits + visits, previous_probability + probability

    if not scores:
        return None
    best = min(
        scores,
        key=lambda key: (
            -scores[key][0],
            -scores[key][1],
            len(admitted[key].keys),
            admitted[key].keys,
        ),
    )
    return admitted[best]


class PublicMCTSController(Controller):
    """Select executable moves with exact admission after determinized MCTS."""

    def __init__(self, checkpoint, sims, leaves):
        super().__init__()
        self.footprints = orientation_footprints()
        with tf.device("/CPU:0"):
            network, config, self.return_scale = load_placement_checkpoint(
                checkpoint, sims=sims, leaves=leaves
            )
            self.searcher = PlacementMCTS(network, config)
            self.searcher._fullb = leaves
            self.searcher._net_eval(
                np.zeros((leaves, MODEL_ROWS, 10, 1), dtype=np.float32),
                np.ones((leaves, 7), dtype=np.int64),
                np.zeros((leaves, 3), dtype=np.float32),
                np.zeros((leaves, MCTS_CANDIDATE_CAPACITY, 18), dtype=np.float32),
                np.ones((leaves, MCTS_CANDIDATE_CAPACITY), dtype=bool),
            )

    def decide(self, observation):
        start = perf_counter()
        position = self.collect(observation)
        choice, reason = self.select_fallback(position)
        attempted = matched = False
        if reason in {"inactive", "keep"} and position.coverage_complete:
            if position.observation.pending or not position.bag_remainders:
                reason = "mcts_public_state_fallback"
            else:
                root = public_root(position, self.max_holes)
                attempted = True
                with tf.device("/CPU:0"):
                    searched = self.searcher.search([root], self.return_scale, [0.0])[0]
                candidate = rank_matches(position, searched, self.footprints)
                if candidate is None:
                    reason = "mcts_unmatched_fallback"
                else:
                    choice = candidate
                    matched = True
                    reason = f"mcts_{reason}"
        if choice is not None:
            self.commit(position, choice)
        elapsed = (perf_counter() - start) * 1000
        return Decision(
            choice,
            reason,
            elapsed,
            position.coverage_complete,
            elapsed > DEADLINE_MS,
            matched,
            attempted,
        )


def run_episode(controller, game, steps, enforce_deadline):
    controller.reset()
    timings, bank_path, misses = [], [], []
    counts, reasons = Counter(), Counter()
    observation = game.public()
    died = False
    ready = 0
    for index in range(steps):
        start = perf_counter()
        decision = controller.decide(observation)
        keys = serialize(decision.keys) if decision.keys else None
        elapsed = (perf_counter() - start) * 1000
        timings.append(elapsed)
        reasons[decision.reason] += 1
        counts["mcts_attempts"] += decision.inference_attempted
        counts["mcts_matches"] += decision.used_inference
        if elapsed > DEADLINE_MS:
            misses.append(index)
            if enforce_deadline:
                break
        elif keys is not None:
            ready += 1
        if keys is None:
            counts["coverage_failures"] += 1
            break

        before = int(observation["b2b_combo_garbage"][0])
        played = game.play(keys)
        observation = played.observation
        bank_path.append(played.bank)
        counts["realized_attack"] += played.attack
        counts["productive_attack"] += played.productive
        counts["breaks"] += played.broke
        counts["activations"] += before < 0 <= played.bank
        counts["combo_uplift"] += played.combo_uplift
        counts["surge_bonus"] += played.surge
        died = played.died
        if died:
            break

    locks = len(bank_path)
    terminal_bank = bank_path[-1] if bank_path else -1
    cashable = 0 if died else surge_potential(terminal_bank)
    return dict(
        locks=locks,
        own_death=died,
        breaks=counts["breaks"],
        activations=counts["activations"],
        realized_attack=counts["realized_attack"],
        realized_app=counts["realized_attack"] / locks if locks else None,
        productive_attack=counts["productive_attack"],
        productive_app=counts["productive_attack"] / locks if locks else None,
        combo_uplift=counts["combo_uplift"],
        surge_bonus=counts["surge_bonus"],
        terminal_bank=terminal_bank,
        cashable_terminal_surge_potential=cashable,
        realized_plus_cashable_app=(counts["realized_attack"] + cashable) / locks
        if locks
        else None,
        bank_path=bank_path,
        coverage_failures=counts["coverage_failures"],
        mcts_attempts=counts["mcts_attempts"],
        mcts_matches=counts["mcts_matches"],
        reasons=dict(reasons),
        latency_ms=dict(
            zip(
                ("median", "p95", "p99", "max"),
                np.percentile(timings, (50, 95, 99, 100)).tolist(),
            )
        ),
        timings=timings,
        misses=len(misses),
        keys_ready_within_deadline=ready,
        timely_prefix_locks=misses[0] if misses else locks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--sims", type=int, default=256)
    parser.add_argument("--leaves", type=int, default=8)
    parser.add_argument("--enforce-deadline", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.count < 1 or args.sims < 0 or not 1 <= args.leaves <= 16:
        parser.error(
            "Expected positive steps and count, nonnegative sims and 1–16 leaves"
        )

    player = PublicMCTSController(args.checkpoint, args.sims, args.leaves)
    results = dict(
        checkpoint=str(args.checkpoint),
        sims=args.sims,
        leaves=args.leaves,
        device="CPU",
        determinization="one public-history sample per root",
        deadline_ms=DEADLINE_MS,
        enforce_deadline=args.enforce_deadline,
        episodes=[],
    )
    seeds = args.seeds or range(args.seed, args.seed + args.count)
    for seed in seeds:
        game = MatchedEnv(seed, PressureLaw(), args.steps)
        row = run_episode(player, game, args.steps, args.enforce_deadline)
        row["seed"] = seed
        results["episodes"].append(row)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(
            seed,
            row["locks"],
            row["realized_plus_cashable_app"],
            row["breaks"],
            row["own_death"],
            row["misses"],
            row["latency_ms"],
            flush=True,
        )


if __name__ == "__main__":
    main()
