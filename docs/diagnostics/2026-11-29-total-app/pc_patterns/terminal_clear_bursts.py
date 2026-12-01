"""Enumerate consecutive difficult-clear suffixes that empty a four-row field."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import gzip
import json
from pathlib import Path

from chain_audit import FULL, score, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_tsd_pc2 import pack, rows, tiles


def propose(targets, total, k, catalog):
    candidates = defaultdict(set)
    for end in targets:
        last = rows(end)[-(total - k) :] if total > k else []
        for clears in combinations(range(total), k):
            rest = iter(last)
            filled = pack(
                [0] * (4 - total)
                + [FULL if i in clears else next(rest) for i in range(total)]
            )
            required = [FULL << (10 * (4 - total + i)) for i in clears]
            for p, footprints in catalog.items():
                if p == 4 and total > k:
                    continue
                for tile in footprints:
                    if tile & ~filled or not all(tile & r for r in required):
                        continue
                    candidates[filled ^ tile, p].add(end)
    return candidates


def resolve(engine, candidates, k, pc, rules):
    indexed = list(candidates)
    result = []
    for start in range(0, len(indexed), 128):
        portion = indexed[start : start + 128]
        a = engine.enumerate(
            [rows(b) for b, p in portion],
            [(p, 0, 1, 2, 3, 4, 5) for b, p in portion],
            [4] * len(portion),
            [-1] * len(portion),
        )
        for i, (b, p) in enumerate(portion):
            seen = set()
            for j in range(a.offsets[i], a.offsets[i + 1]):
                if (
                    a.moves[j, 0]
                    or a.effects[j, 2] != k
                    or a.effects[j, 4]
                    or (not pc and not a.moves[j, -1])
                ):
                    continue
                after = pack(a.boards[j])
                spin = int(a.moves[j, -1])
                if after not in candidates[b, p] or (after, spin) in seen:
                    continue
                keys = tuple(lock_keys(a.keys[j].tolist()))
                board, lines, s, _ = move_board(rows(b), p, p, keys, rules)
                assert (
                    board == rows(after)
                    and s == spin
                    and lines == k
                    and (not any(board)) == pc
                )
                result.append((b, p, after, spin, keys))
                seen.add((after, spin))
    return result


def partitions(n):
    if not n:
        yield ()
    for i in range(1, n + 1):
        for suffix in partitions(n - i):
            yield (i, *suffix)


def maximum(seq):
    bank, combo = 4, -1
    gain = 0
    for i, lines in enumerate(seq):
        (bank, combo, a), _, _ = score(
            lines, 2 if lines <= 3 else 0, i == len(seq) - 1, bank, combo
        )
        gain += a
    return gain + bank - 4


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose fresh output")
    rules = shapes_and_kicks()
    engine = load_rollout()
    catalog = tiles(rules[0])
    goals = [s for s in partitions(4) if maximum(s) >= 13]
    orders = sorted(
        {s[i:] for s in goals for i in range(len(s))}, key=lambda s: (len(s), s)
    )
    states, arcs = {}, {}
    for seq in orders:
        pc = len(seq) == 1
        targets = {0} if pc else states[seq[1:]]
        q = propose(targets, sum(seq), seq[0], catalog)
        edges = resolve(engine, q, seq[0], pc, rules)
        arcs[seq] = edges
        states[seq] = {b for b, _, _, _, _ in edges}
        print(seq, len(q), len(states[seq]), len(edges), flush=True)
    result = dict(
        targets=goals, arcs=[dict(lines=seq, actions=arcs[seq]) for seq in orders]
    )
    with args.output.open("xb") as stream:
        stream.write(
            gzip.compress(
                json.dumps(result, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )


if __name__ == "__main__":
    main()
