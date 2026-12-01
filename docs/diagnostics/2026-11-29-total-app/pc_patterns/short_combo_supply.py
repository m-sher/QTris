"""Bound non-PC attack on exact five-bag tapes without fixing board geometry."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from chain_audit import PIECES, score, seed_draws


def relaxed_actions(piece, allow_triples):
    # Every physical non-PC difficult clear is covered or dominated at equal cost.
    yield 0, 0
    if piece == PIECES.index("O"):
        return
    if piece == PIECES.index("T"):
        for rows in range(1, 4 if allow_triples else 3):
            yield rows, 2
    else:
        max_rows = 4 if piece == PIECES.index("I") else 3
        for rows in range(1, max_rows + 1):
            yield rows, 3


def upper(tapes, held, length, allow_triples, one_t):
    """Keep best credit for each hold, streak, T-in-streak flag and total rows."""
    samples = len(tapes)
    batch = np.arange(samples)
    flags = 2 if one_t else 1
    states = np.full((samples, 8, length + 1, flags, 15), -1000, dtype=np.int16)
    states[batch, held, 0, 0, 0] = 0
    for draws in tapes.T:
        nxt = np.full_like(states, -1000)
        for current in range(1, 8):
            subset = batch[draws == current]
            if not len(subset):
                continue
            for hold in range(1, 8):
                for piece, after_hold in {(current, hold), (hold, current)}:
                    old = states[subset, hold]
                    best = np.maximum(
                        nxt[subset, after_hold, 0, 0], old.max(axis=(1, 2))
                    )
                    nxt[subset, after_hold, 0, 0] = best
                    for rows, spin in relaxed_actions(piece, allow_triples):
                        if not rows:
                            continue
                        is_t = piece == PIECES.index("T")
                        for flag in range(1 if one_t and is_t else flags):
                            after_flag = int(one_t and (flag or is_t))
                            for streak in range(length):
                                generated = score(rows, spin, False, 4, streak - 1)[0][
                                    2
                                ]
                                new = old[:, streak, flag, :-rows] + generated + 1
                                ix = (
                                    subset,
                                    after_hold,
                                    streak + 1,
                                    after_flag,
                                    slice(rows, None),
                                )
                                nxt[ix] = np.maximum(nxt[ix], new)
        states = nxt
    # Force a neutral combo seam. This undercounts routes that straddle this seam.
    return states[batch, held, 0, 0, 14]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    seeds = [
        int.from_bytes(
            sha256(f"qtris-five-bag-upper-v1/{i}".encode()).digest()[:4], "big"
        )
        % 2147483647
        for i in range(args.samples)
    ]
    tapes = np.array([[PIECES.index(p) for p in seed_draws(s, 35)] for s in seeds])
    held = np.array([i % 7 + 1 for i in range(args.samples)])
    cases = []
    for limit, allow, one_t in [
        (2, True, False),
        (3, True, False),
        (4, True, False),
        (3, False, True),
        (4, False, True),
    ]:
        results = upper(tapes, held, limit, allow, one_t).tolist()
        cases.append(
            dict(
                max_streak=limit,
                allow_full_triple=allow,
                at_most_one_t_per_streak=one_t,
                scores=results,
            )
        )
        print(limit, allow, one_t, Counter(results), flush=True)
    args.out.write_text(
        json.dumps(
            dict(seeds=seeds, held=held.tolist(), locks=35, rows=14, cases=cases),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
