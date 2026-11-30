"""Gauge ten-lock bank-preserving perfect clears on sampled seven-bag streams."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from TetrisEnv.CPublicPC import CPublicPC
from TetrisEnv.CSurvivalRollout import CSurvivalRollout
from TetrisEnv.TetrioRandom import TetrioRNG

from qtris.survival.game import MatchedEnv, PressureLaw, surge_potential


LOCKS = 10
ROWS = 4
TARGET = 12
T = 6
POPCOUNT = np.array([row.bit_count() for row in range(1024)], dtype=np.int16)
COL_BITS = np.uint16(1) << np.arange(10, dtype=np.uint16)


@dataclass(frozen=True)
class Step:
    move: tuple[int, ...]
    keys: tuple[int, ...]
    effects: tuple[int, ...]


@dataclass(frozen=True)
class State:
    board: np.ndarray
    draw: int
    hold: int
    bank: int
    combo: int
    attack: int
    path: tuple[Step, ...]


def supply(seed):
    rng = TetrioRNG(seed)
    return np.asarray([piece.value for _ in range(3) for piece in rng.next_bag()])


def public_pieces(raw, draw, hold):
    return [int(raw[draw]), int(hold), *map(int, raw[draw + 1 : draw + 6])]


def combo_attack(base, combo):
    return base * (4 + max(0, combo)) // 4


@cache
def credit_upper_bound(locks, lines, combo, available_t):
    if not 1 <= lines <= min(ROWS, 4 * locks):
        return -100
    if locks == 1:
        return combo_attack(6, combo) + 1

    best = credit_upper_bound(locks - 1, lines, -1, available_t)
    early_pc = lines - 2 if LOCKS - locks + 1 == 5 else 0
    for cleared in range(1, lines):
        next_lines = lines - cleared
        if cleared == early_pc:
            best = max(
                best,
                combo_attack(6, combo)
                + 1
                + credit_upper_bound(locks - 1, next_lines, combo + 1, available_t),
            )
        best = max(
            best,
            combo_attack(cleared, combo)
            + 1
            + credit_upper_bound(locks - 1, next_lines, combo + 1, available_t),
        )
        if available_t:
            best = max(
                best,
                combo_attack(2 * cleared + 1, combo)
                + 1
                + credit_upper_bound(locks - 1, next_lines, combo + 1, available_t - 1),
            )
    return best


def t_spin_setup(board):
    bottom = board[:, -4:]
    density = POPCOUNT[bottom[:, :-1]] + POPCOUNT[bottom[:, 1:]]
    score = np.zeros(len(board), dtype=np.int16)
    for center in range(1, 9):
        center_mask = 1 << center
        cross = 7 << (center - 1)
        upright = ((bottom[:, :-1] & center_mask) == 0) & ((bottom[:, 1:] & cross) == 0)
        inverted = ((bottom[:, 1:] & center_mask) == 0) & (
            (bottom[:, :-1] & cross) == 0
        )
        score = np.maximum(score, (density * (upright | inverted)).max(axis=1))
    return score


def step_data(moves, keys, effects):
    return Step(tuple(map(int, moves)), tuple(map(int, keys)), tuple(map(int, effects)))


def expand(engine, raw, states, depth, width, initial_bank, target):
    batch = engine.enumerate(
        np.stack([state.board for state in states]),
        [public_pieces(raw, state.draw, state.hold) for state in states],
        [state.bank for state in states],
        [state.combo for state in states],
    )
    prev = np.repeat(np.arange(len(states)), np.diff(batch.offsets))
    banks, combos, _, attacks, deaths = batch.effects.T
    old_banks = np.array([state.bank for state in states])[prev]
    idx = np.flatnonzero((deaths == 0) & (banks >= old_banks))
    remaining = LOCKS - depth
    boards = batch.boards[idx]
    remaining_rows = (POPCOUNT[boards].sum(axis=1) + remaining * 4) // 10
    fits = np.count_nonzero(boards, axis=1) <= remaining_rows
    idx, remaining_rows = idx[fits], remaining_rows[fits]
    origins = prev[idx]
    old_draw = np.array([state.draw for state in states])[origins]
    old_hold = np.array([state.hold for state in states])[origins]
    draws = old_draw + 1 + ((old_hold == 0) & (batch.moves[idx, 0] != 0))
    holds = batch.next_pieces[idx, 1]
    earned = np.array([state.attack for state in states])[origins] + attacks[idx]
    progress = earned + banks[idx] - initial_bank

    ts = np.r_[0, np.cumsum(raw == T)]
    available_t = ts[draws + remaining + (holds == 0)] - ts[draws] + (holds == T)
    remaining_credit = np.fromiter(
        (
            credit_upper_bound(remaining, int(lines), int(combo), int(available))
            for lines, combo, available in zip(
                remaining_rows, combos[idx], available_t, strict=True
            )
        ),
        dtype=np.int16,
        count=len(idx),
    )
    viable = np.flatnonzero(progress + remaining_credit >= target)
    score = (
        24 * progress[viable]
        - batch.board_cost[idx[viable]]
        + 2 * remaining_credit[viable]
        + 3 * t_spin_setup(batch.boards[idx[viable]]) * (available_t[viable] > 0)
    )
    ranked = viable[np.argsort(-score, kind="stable")]

    unique = {}
    for j in ranked:
        a = idx[j]
        key = batch.boards[a].tobytes(), draws[j], holds[j], banks[a], combos[a]
        unique.setdefault(key, j)

    quota = max(1, width // 14)
    seen = Counter()
    diverse, overflow = [], []
    for j in unique.values():
        stratum = int(remaining_rows[j]), int(holds[j]), int(draws[j])
        group = diverse if seen[stratum] < quota else overflow
        group.append(j)
        seen[stratum] += 1
    selected = (diverse + overflow)[:width]
    states = [
        State(
            batch.boards[a].copy(),
            int(draws[j]),
            int(holds[j]),
            int(banks[a]),
            int(combos[a]),
            int(earned[j]),
            states[prev[a]].path
            + (step_data(batch.moves[a], batch.keys[a], batch.effects[a]),),
        )
        for j in selected
        for a in (idx[j],)
    ]
    return states, dict(
        candidates=len(batch.moves),
        viable=len(viable),
        distinct=len(unique),
        kept=len(states),
    )


def replay(seed, raw, bank, combo, path):
    game = MatchedEnv(seed, PressureLaw(), len(path))
    game._scorer._b2b = bank
    game._scorer._combo = combo
    draw, hold, attack = 0, 0, 0
    initial_bank = bank
    records = []
    for step in path:
        observed = game.public()
        public = public_pieces(raw, draw, hold)
        if public != observed["pieces"].tolist():
            raise RuntimeError("Seven-bag stream disagrees with real gameplay")
        before = ((game._board != 0) * COL_BITS).sum(axis=1, dtype=np.uint16)
        result = game.play(np.asarray(step.keys, dtype=np.int64))
        next_combo = int(result.observation["b2b_combo_garbage"][1])
        effect = result.bank, next_combo, result.lines, result.attack, int(result.died)
        if effect != step.effects or result.died or result.broke:
            raise RuntimeError("Native witness failed real executable score parity")
        records.append(
            dict(
                board=before.tolist(),
                pieces=public,
                bank=bank,
                combo=combo,
                move=step.move,
                keys=step.keys,
                effects=effect,
            )
        )
        use_hold = step.move[0]
        draw, hold = draw + 1 + (use_hold and not hold), public[0] if use_hold else hold
        bank, combo = result.bank, next_combo
        attack += result.attack
    if game._board.any() or not path[-1].effects[2]:
        raise RuntimeError("Verified path failed to end in a perfect clear")
    return dict(
        attack=attack,
        bank=bank,
        credit=attack + surge_potential(bank) - surge_potential(initial_bank),
        locks=len(path),
        records=records,
        raw_draws=raw[: draw + 1].tolist(),
    )


def find(
    seed,
    *,
    width=256,
    prefix_locks=6,
    seconds=3,
    bank=4,
    combo=-1,
    suffix_nodes=20_000,
    target=TARGET,
):
    """Find one verified high-credit ten-lock path within the configured search budget."""
    if not 5 <= prefix_locks < LOCKS or width < 1 or seconds <= 0:
        raise ValueError("Expected 5–9 prefix locks, positive width and positive time")
    if bank < 4 or combo < -1 or suffix_nodes < 1:
        raise ValueError(
            "Expected a surge-eligible bank, valid combo and positive nodes"
        )
    raw = supply(seed)
    engine, pc = CSurvivalRollout(), CPublicPC()
    start = perf_counter()
    stop = start + seconds
    states = [State(np.zeros(40, dtype=np.uint16), 0, 0, bank, combo, 0, ())]
    counts = Counter()
    prefixes = []
    best_found = None
    witness = None
    for depth in range(1, prefix_locks + 1):
        if not states or perf_counter() >= stop:
            break
        states, stats = expand(engine, raw, states, depth, width, bank, target)
        prefixes.append(stats)

    if len(prefixes) == prefix_locks:
        for state in states:
            left = stop - perf_counter()
            if left <= 0:
                break
            counts["queries"] += 1
            result = pc.solve(
                state.board,
                public_pieces(raw, state.draw, state.hold),
                state.bank,
                state.combo,
                max_locks=LOCKS - prefix_locks,
                max_nodes=suffix_nodes,
                timeout_ms=left * 1000,
            )
            counts["nodes"] += result.nodes
            counts["incomplete"] += not result.complete
            if not result.found:
                continue
            counts["perfect_clears"] += 1
            credit = (
                state.attack
                + int(result.effects[:, 3].sum())
                + int(result.effects[-1, 0])
                - bank
            )
            best_found = credit if best_found is None else max(credit, best_found)
            if credit >= target:
                suffix = tuple(
                    step_data(move, keys, effects)
                    for move, keys, effects in zip(
                        result.moves, result.keys, result.effects, strict=True
                    )
                )
                witness = replay(seed, raw, bank, combo, state.path + suffix)
                if witness["credit"] != credit or witness["locks"] != LOCKS:
                    raise RuntimeError(
                        "Verified path disagrees with planned credit or horizon"
                    )
                break
    elapsed = perf_counter() - start
    return dict(
        seed=seed,
        width=width,
        target=target,
        initial_bank=bank,
        initial_combo=combo,
        seconds=elapsed,
        time_reached=elapsed >= seconds,
        prefix=prefixes,
        suffix=dict(counts),
        best_found_credit=best_found,
        witness=witness,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--prefix-locks", type=int, default=6)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--initial-bank", type=int, default=4)
    parser.add_argument("--initial-combo", type=int, default=-1)
    parser.add_argument("--suffix-nodes", type=int, default=20_000)
    parser.add_argument("--target", type=int, default=TARGET)
    args = parser.parse_args()
    results = []
    for seed in range(args.seed, args.seed + args.games):
        row = find(
            seed,
            width=args.width,
            prefix_locks=args.prefix_locks,
            seconds=args.seconds,
            bank=args.initial_bank,
            combo=args.initial_combo,
            suffix_nodes=args.suffix_nodes,
            target=args.target,
        )
        results.append(row)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(
            seed,
            row["best_found_credit"],
            bool(row["witness"]),
            round(row["seconds"], 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
