"""Replay the cycle witnesses through MatchedEnv with real or scripted bag draws."""

import argparse
import json
from pathlib import Path

import numpy as np

PIECES = "IJLOSTZ"
INITIAL_BAG = np.array([7, 3, 4, 5, 1, 2, 6], dtype=np.int8)
BITS = np.uint16(1) << np.arange(10, dtype=np.uint16)
MAX_SEED = 2147483647


def match_bag_prefix(seeds, rng_state, pattern):
    bag = np.tile(INITIAL_BAG, (len(seeds), 1))
    rows = np.arange(len(seeds))
    for i in range(6, 0, -1):
        rng_state = (16807 * rng_state) % MAX_SEED
        j = (((rng_state - 1) / 2147483646.0) * (i + 1)).astype(np.intp)
        bag[:, i], bag[rows, j] = bag[rows, j], bag[:, i].copy()
    match = np.ones(len(seeds), dtype=bool)
    for i, piece in enumerate(pattern):
        if piece != "?":
            match &= bag[:, i] == PIECES.index(piece) + 1
    return seeds[match], rng_state[match]


def find_seed(case, low, count):
    phase = case["possible_bag_phases"][0]
    pattern = "?" * phase + case["raw_draws"]
    bag_patterns = [pattern[i : i + 7] for i in range(0, len(pattern), 7)]
    for begin in range(low, low + count, 150_000):
        seeds = np.arange(begin, min(begin + 150_000, low + count), dtype=np.int64)
        state = seeds
        for bag_pattern in bag_patterns:
            seeds, state = match_bag_prefix(seeds, state, bag_pattern)
            if not len(seeds):
                break
        if len(seeds):
            return int(seeds[0])
    return None


def repair_tail(raw, phase):
    consumed_in_last_bag = (len(raw) + phase) % 7
    if consumed_in_last_bag:
        raw += "".join(
            piece for piece in PIECES if piece not in raw[-consumed_in_last_bag:]
        )
    while len(raw) < 16:
        raw += PIECES
    return raw


def initialize(case, seed):
    from qtris.survival.game import MatchedEnv, PressureLaw
    from TetrisEnv.Pieces import PieceType
    from TetrisEnv.TetrioRandom import TetrioRNG

    phase = case["possible_bag_phases"][0]
    env = MatchedEnv(seed or 1, PressureLaw(), length=10)
    if seed is None:
        draws = repair_tail(case["raw_draws"], phase)
        active = PieceType[draws[0]]
        env._next_bag = [PieceType[name] for name in draws[1:]]
    else:
        env._tetrio_rng = TetrioRNG(seed)
        env._next_bag = env._tetrio_rng.next_bag()[phase:]
        active = env._next_bag.pop(0)
        if not env._next_bag:
            env._next_bag = env._tetrio_rng.next_bag()
    env._active_piece = env._spawn_piece(active)
    env._queue = env._fill_queue([])
    env._hold_piece = PieceType[case["initial_hold"]]
    env._scorer._b2b = 4
    env._scorer._combo = -1
    return env


def replay(name, case, expected, seed, key_source):
    env = initialize(case, seed)
    observed_parts = env.public()["pieces"]
    first_public = "".join(
        PIECES[i - 1] for i in [observed_parts[0], *observed_parts[2:]]
    )
    banks = []
    for i, reference in enumerate(expected["events"]):
        active = env._active_piece.piece_type.name
        if active != case["raw_draws"][i]:
            raise ValueError(f"{name} effective draw at lock {i + 1}: {active}")
        keys = reference["keys"] if key_source == "native" else case["moves"][i]["keys"]
        lock = env.play(keys)
        bank, combo = lock.bank, int(lock.observation["b2b_combo_garbage"][1])
        board = ((env._board != 0) * BITS).sum(axis=1, dtype=np.uint16)
        expected_board = np.array(
            [0] * 36 + reference["bottom_four_masks"], dtype=np.uint16
        )
        if (
            lock.died
            or lock.broke
            or (lock.lines, lock.attack, bank, combo)
            != (
                reference["clears"],
                reference["attack"],
                reference["bank"],
                reference["combo"],
            )
            or not np.array_equal(board, expected_board)
        ):
            raise ValueError(
                f"{name} exact {key_source} replay mismatch at lock {i + 1}"
            )
        banks.append(bank)
    return {
        "last_bank": banks[-1],
        "first_active_and_five_previews": first_public,
        "final_hold": env._hold_piece.name,
        "lock_count": len(banks),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--seed-count", type=int, default=6_000_000)
    parser.add_argument("--find-seeds-only", action="store_true")
    args = parser.parse_args()
    inputs = Path(__file__).parent
    cases = json.loads((inputs / "tsd_pc2.json").read_text())
    expected = json.loads((inputs / "verified.json").read_text())
    seeds = {
        name: find_seed(cases[name], args.seed_start, args.seed_count)
        for name in expected
    }
    results = {"seeds": seeds, "seed_range": [args.seed_start, args.seed_count]}
    if not args.find_seeds_only:
        for name, case_result in expected.items():
            seed = seeds[name]
            data = {
                "seed": seed,
                "source": "TetrioRNG"
                if seed is not None
                else "scripted legal seven-bags",
                "initialized_context": (
                    "Empty board with manually initialized active/hold, bag phase, "
                    "and payable bank 4. Reachability from reset with this bank/hold "
                    "is outside this verification."
                ),
            }
            for key_source in ("static", "native"):
                data[key_source] = replay(
                    name, cases[name], case_result, seed, key_source
                )
            results[name] = data
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    main()
