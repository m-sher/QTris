"""Gauge a public perfect-clear book with Sold Slear as its preserving fallback."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_frontier import offline
from retro_book import LOCKS, choose, load_book, payable, score_lock


def exact_book_lock(batch, action, bank, combo):
    after_bank, after_combo, attack = score_lock(bank, combo, action.lines, action.base)
    expected = np.asarray(
        (0,) * (40 - len(action.board)) + action.board, dtype=np.uint16
    )
    indices = np.flatnonzero(
        np.all(
            batch.effects == [after_bank, after_combo, action.lines, attack, 0], axis=1
        )
        & np.all(batch.boards == expected, axis=1)
        & (batch.moves[:, 0] == (action.keys[0] == 1))
        & (batch.next_pieces[:, 1] == action.held)
    )
    if not len(indices):
        return None
    preferred = np.full(15, 11, dtype=np.int8)
    preferred[: len(action.keys)] = action.keys
    exact = indices[np.all(batch.keys[indices] == preferred, axis=1)]
    index = int((exact if len(exact) else indices)[0])
    return index, expected, after_bank, after_combo, attack


class RetroOverride:
    def __init__(self, book, args):
        self.book = book
        self.args = args
        self.counts = Counter()
        self.attempts = []
        self.states = None
        self.current = None

    def abort(self, lock, reason, board):
        self.counts[reason] += 1
        if self.current is not None:
            self.counts["abandoned"] += 1
            self.current.update(
                status=reason,
                fallback_lock=lock + 1,
                abandoned_occupied=int(offline().BITS[board].sum()),
            )
        self.states = self.current = None

    def select(
        self,
        batch,
        board,
        pieces,
        bank,
        combo,
        remainder,
        baseline,
        lock,
        left,
        started,
    ):
        entering = self.states is None
        if entering:
            if left < LOCKS or board.any():
                return None
            self.counts["considered_entries"] += 1
            target = self.args.cold_target if bank < 4 else self.args.warm_target
            initial_bank = bank
            states = self.book.roots
            earned = 0
        else:
            if (
                not np.array_equal(board, self.expected)
                or (bank, combo) != self.counters
            ):
                self.abort(lock, "public_state_changed", board)
                return None
            states = self.states
            initial_bank = self.current["initial_bank"]
            target = self.current["target"]
            earned = self.current["attack"]
        active, hold, *preview = map(int, pieces)
        deadline = min(started + 0.097, perf_counter() + self.args.book_ms / 1000)
        try:
            decision = choose(
                self.book,
                states,
                (active, *preview),
                remainder,
                hold,
                bank,
                combo,
                self.args.samples,
                self.args.salt,
                target,
                earned,
                initial_bank,
                deadline=deadline,
            )
        except TimeoutError:
            self.abort(lock, "book_timeout", board)
            return None
        if decision is None:
            self.abort(lock, "no_compatible_route", board)
            return None
        action, target_samples, complete_samples = decision
        if entering and (
            complete_samples < self.args.min_completion_samples
            or target_samples < self.args.min_target_samples
        ):
            self.counts["below_entry_threshold"] += 1
            return None
        exact = exact_book_lock(batch, action, bank, combo)
        if exact is None:
            self.abort(lock, "no_exact_lock", board)
            return None
        if perf_counter() >= deadline:
            self.abort(lock, "book_timeout", board)
            return None
        index, expected, after_bank, after_combo, attack = exact
        if entering:
            self.counts["started"] += 1
            self.current = dict(
                first_lock=lock + 1,
                initial_bank=bank,
                target=target,
                attack=0,
                locks=0,
                entry_target_samples=target_samples,
                entry_completion_samples=complete_samples,
            )
            self.attempts.append(self.current)
        self.counts["chosen_locks"] += 1
        self.counts["changed_choices"] += index != baseline
        self.current["locks"] += 1
        self.current["attack"] += attack
        self.states = action.states
        self.expected = expected
        self.counters = after_bank, after_combo
        if self.current["locks"] == LOCKS:
            if expected.any():
                raise RuntimeError("Compiled book completion is occupied")
            credit = (
                self.current["attack"] + payable(after_bank) - payable(initial_bank)
            )
            self.current.update(status="completed", credit=credit, last_lock=lock + 1)
            self.counts["completed"] += 1
            self.counts["completed_at_target"] += credit >= target
            self.states = self.current = None
        return index

    def report(self):
        return dict(counts=dict(self.counts), attempts=self.attempts)


def summary(games, cap):
    locks = sum(game["locks"] for game in games)
    attack = sum(game["counts"].get("attack", 0) for game in games)
    ending_bank = sum(game["payable"] for game in games)
    values = dict(
        locks=locks,
        survivors=sum(game["locks"] == cap and not game["died"] for game in games),
        breaks=sum(game["counts"].get("breaks", 0) for game in games),
        deadline_misses=sum(game["counts"].get("over_100_ms", 0) for game in games),
        perfect_clears=sum(
            sum(
                value for kind, value in game["counts"].items() if kind.startswith("PC")
            )
            for game in games
        ),
        attack=attack,
        payable=ending_bank,
        pooled_total_app=(attack + ending_bank) / locks if locks else None,
    )
    if games and "retro_book" in games[0]:
        attempts = Counter()
        for game in games:
            attempts.update(game["retro_book"]["counts"])
        values["retro_book"] = dict(attempts)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--min-completion-samples", type=int, default=4)
    parser.add_argument("--min-target-samples", type=int, default=2)
    parser.add_argument("--warm-target", type=int, default=12)
    parser.add_argument("--cold-target", type=int, default=10)
    parser.add_argument("--salt", type=int, default=0)
    parser.add_argument("--book-ms", type=float, default=10)
    parser.add_argument("--selections", type=int, default=768)
    parser.add_argument("--node", default="node")
    parser.add_argument("--no-verify", dest="verify", action="store_false")
    parser.add_argument("--merged", action="store_true")
    parser.add_argument("--warm-library", type=Path)
    parser.add_argument("--warm-nodes", type=int, default=300_000)
    parser.add_argument("--warm-min-profit", type=float, default=0.4)
    parser.add_argument("--warm-min-advantage", type=float, default=0)
    parser.add_argument("--warm-fallback-rate", type=float, default=1.0)
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 0 < args.seed <= args.seed + args.count - 1 < 2147483647
    ):
        parser.error("Expected a fresh output and valid seed range")
    if not (
        min(args.count, args.steps, args.selections, args.warm_target, args.cold_target)
        > 0
        and 0 < args.book_ms < 100
        and 1
        <= max(args.min_target_samples, args.min_completion_samples)
        <= args.samples
        and min(args.min_target_samples, args.min_completion_samples) >= 1
    ):
        parser.error("Invalid game, sample or time limits")
    if args.warm_library is not None:
        if (
            not 1 <= args.warm_target <= 63
            or not 0 <= args.warm_min_profit <= 1
            or not all(
                isfinite(x) for x in (args.warm_min_advantage, args.warm_fallback_rate)
            )
            or args.warm_nodes < 1
        ):
            parser.error("Invalid compiled warm controller limits")
        args.merged = True
    args.engine, args.ms, args.threads, args.sold_bag = "sold", None, 1, "public"
    args.pose_only = False
    args.trajectory = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from external_teacher import engine_process, play_game

    os.environ["QTRIS_SOLD_WEIGHTS"] = '{"perfect_clear": "18"}'
    compiled = args.book.read_bytes()
    book = load_book(json.loads(compiled), merged=args.merged)
    rollout, rng = offline().native_modules()
    solver = rollout()
    result = {}
    with ExitStack() as stack:
        warm = None
        if args.warm_library is not None:
            from retro_warm import (
                NativeWarm,
                PackedBook,
                WarmCycle,
                WarmLimits,
                load_library,
            )

            warm = stack.enter_context(
                NativeWarm(load_library(args.warm_library), PackedBook(book))
            )
            limits = WarmLimits(
                args.warm_target,
                args.warm_nodes,
                args.book_ms,
                args.warm_min_profit,
                args.warm_min_advantage,
                args.warm_fallback_rate,
            )
        for enabled in (False, True):
            mode = ("warm_bellman" if warm else "book") if enabled else "sold_pc18"
            with engine_process(args) as (propose, profile):
                games = []
                for seed in range(args.seed, args.seed + args.count):
                    intervention = None
                    if enabled:
                        intervention = (
                            WarmCycle(warm, limits)
                            if warm
                            else RetroOverride(book, args)
                        )
                    games.append(
                        play_game(args, seed, solver, rng, propose, intervention)
                    )
                    print(
                        mode,
                        seed,
                        "locks",
                        games[-1]["locks"],
                        "app",
                        games[-1]["total_app"],
                        flush=True,
                    )
            result[mode] = dict(
                profile=profile, summary=summary(games, args.steps), games=games
            )
    with args.output.open("x") as output:
        json.dump(
            dict(
                book_sha256=sha256(compiled).hexdigest(),
                wasm_sha256=sha256(args.wasm.read_bytes()).hexdigest(),
                options=vars(args),
                arms=result,
                merged_graph=book.stats() if args.merged else None,
            ),
            output,
            indent=2,
            default=str,
        )
        output.write("\n")
    print(json.dumps({name: arm["summary"] for name, arm in result.items()}))
    if args.verify:
        from qtris.demo.replay_archive import archive_evaluation

        for name, arm in result.items():
            archive_evaluation(
                arm["games"],
                title=f"PC10 book · {name}",
                cap=args.steps,
                source=args.output,
            )


if __name__ == "__main__":
    main()
