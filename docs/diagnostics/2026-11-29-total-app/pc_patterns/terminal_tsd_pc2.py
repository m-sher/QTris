"""Enumerate four-row boards that finish with a full T-spin double then a PC double."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

from chain_audit import FULL, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout


def tiles(shapes):
    catalog = defaultdict(set)
    for piece, orientations in shapes.items():
        for shape in orientations:
            top = min(y for y, x in shape)
            left = min(x for y, x in shape)
            norm = [(y - top, x - left) for y, x in shape]
            for y0 in range(4 - max(y for y, x in norm)):
                for x0 in range(10 - max(x for y, x in norm)):
                    bits = sum(1 << ((y + y0) * 10 + x + x0) for y, x in norm)
                    catalog[piece].add(bits)
    return {piece: sorted(masks) for piece, masks in catalog.items()}


def rows(mask):
    return [0] * 36 + [(mask >> (10 * y)) & FULL for y in range(4)]


def pack(board):
    return sum(int(x) << (10 * i) for i, x in enumerate(board[-4:]))


def verified(engine, targets, rules):
    found = defaultdict(dict)
    keys = list(targets)
    for start in range(0, len(keys), 96):
        chunk = keys[start : start + 96]
        batch = engine.enumerate(
            [rows(m) for m, p in chunk],
            [(p, 0, 1, 2, 3, 4, 5) for m, p in chunk],
            [4] * len(chunk),
            [-1] * len(chunk),
        )
        for i, orig in enumerate(chunk):
            before, piece = orig
            for j in range(batch.offsets[i], batch.offsets[i + 1]):
                if batch.moves[j, 0] or batch.effects[j, 4] or batch.effects[j, 2] != 2:
                    continue
                after = pack(batch.boards[j])
                flags = targets[orig].get(after)
                if flags is None or (flags and batch.moves[j, -1] != 2):
                    continue
                k = tuple(lock_keys(batch.keys[j].tolist()))
                new, lines, spin, _ = move_board(rows(before), piece, piece, k, rules)
                assert new == rows(after) and lines == 2 and (not flags or spin == 2)
                found[orig].setdefault(after, k)
    return found


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rules = shapes_and_kicks()
    catalog = tiles(rules[0])
    engine = load_rollout()
    rectangle = (FULL | (FULL << 10)) << 20
    terminal = defaultdict(dict)
    for piece, masks in catalog.items():
        for tile in masks:
            if tile & ~rectangle or not (tile & (FULL << 20) and tile & (FULL << 30)):
                continue
            terminal[rectangle ^ tile, piece][0] = False
    last_moves = verified(engine, terminal, rules)
    finals = defaultdict(list)
    for (m, p), found in last_moves.items():
        finals[m].append(dict(piece=p, keys=found[0]))
    roots = defaultdict(dict)
    for m in finals:
        post = rows(m)[-2:]
        for full in combinations(range(4), 2):
            keep = iter(post)
            filled = pack([FULL if y in full else next(keep) for y in range(4)])
            for t in catalog[6]:
                if t & ~filled:
                    continue
                before = filled ^ t
                if FULL in rows(before):
                    continue
                roots[before, 6][m] = True
    tsd = verified(engine, roots, rules)
    records = []
    for (m, p), routes in sorted(tsd.items()):
        for endpoint, keys in sorted(routes.items()):
            for finish in finals[endpoint]:
                records.append(dict(before=m, after_t=endpoint, t_keys=keys, **finish))
    result = dict(
        static_last=len(terminal),
        legal_last=len(finals),
        static_t=len(roots),
        legal_t=len(tsd),
        routes=records,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"))
        stream.write("\n")
    print({k: v for k, v in result.items() if k != "routes"}, len(records))


if __name__ == "__main__":
    main()
