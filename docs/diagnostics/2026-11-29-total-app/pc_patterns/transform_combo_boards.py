"""Test translated and reflected combo routes with the real QTris movement rules."""

import argparse
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from chain_audit import PIECES
from combo_refill_motif import FULL, GOAL, compact, full
from pc10_early_pc5 import output, read
from public_streak_teacher import native_step
from retro_reentry import load_rollout
from retro_retile_closure import digest


@cache
def transform_row(row, mirror, shift):
    if mirror:
        row = int(f"{row:010b}"[::-1], 2)
    return ((row << shift) | (row >> (10 - shift))) & FULL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = read(args.catalog)
    engine, goal = load_rollout(), source.get("goal", GOAL)
    flip = {
        PIECES.index(k): PIECES.index(v)
        for k, v in zip("IJLOSTZ", "ILJOZTS", strict=True)
    }
    results, stats = {}, Counter()
    for mirror in (False, True):
        for shift in range(10):
            routes = []
            for row in source["motifs"]:
                positions = [full(row["bits"]), *(s["board"] for s in row["steps"])]
                boards = [
                    np.asarray(
                        [transform_row(v, mirror, shift) for v in b], dtype=np.uint16
                    )
                    for b in positions
                ]
                word = tuple(flip[v] if mirror else v for v in row["word"])
                routes.append((compact(boards[0].tolist()), word, boards, []))
            for i, (lines, spin, attack) in enumerate(goal):
                kept = []
                for base in range(0, len(routes), 96):
                    batch = routes[base : base + 96]
                    a = engine.enumerate(
                        [r[2][i] for r in batch],
                        [[r[1][i], r[1][i], 1, 2, 3, 4, 5] for r in batch],
                        [4 + i] * len(batch),
                        [i - 1] * len(batch),
                    )
                    for j, r in enumerate(batch):
                        lo, hi = a.offsets[j : j + 2]
                        slots = np.flatnonzero(
                            (a.moves[lo:hi, 0] == 0)
                            & (a.moves[lo:hi, 4] == spin)
                            & np.all(
                                a.effects[lo:hi] == [5 + i, i, lines, attack, 0], axis=1
                            )
                            & np.all(a.boards[lo:hi] == r[2][i + 1], axis=1)
                        )
                        if len(slots):
                            r[3].append(native_step(a, int(lo + slots[0])))
                            kept.append(r)
                routes = kept
            stats[f"{int(mirror)}_{shift}"] = len(routes)
            for bits, word, _, steps in routes:
                key = bits, word, tuple(compact(s["board"]) for s in steps)
                results.setdefault(key, dict(bits=bits, word=word, steps=steps))
    if stats["0_0"] != len(source["motifs"]):
        raise ValueError("Identity transfer failed its native parity check")
    output(
        args.output,
        dict(
            source_sha256=digest(args.catalog),
            goal=goal,
            physical_by_transform=dict(stats),
            motifs=list(results.values()),
        ),
    )
    print(len(results), "verified routes", len({k[0] for k in results}), "entry boards")


if __name__ == "__main__":
    main()
