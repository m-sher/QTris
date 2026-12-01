"""Reverse up to three builds between a full T-spin double and a PC double."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from chain_audit import FULL, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_tsd_pc2 import pack, rows, tiles


def t_poses(shapes):
    poses = []
    for s in shapes[6]:
        miny = min(y for y, x in s)
        minx = min(x for y, x in s)
        for dy in range(-miny, 4 - max(y for y, x in s)):
            for dx in range(-minx, 10 - max(x for y, x in s)):
                cells = sum(1 << ((y + dy) * 10 + x + dx) for y, x in s)
                corners = 0
                out = 0
                for y, x in ((0, 0), (0, 2), (2, 0), (2, 2)):
                    y += dy
                    x += dx
                    if not 0 <= x < 10 or y >= 4:
                        out += 1
                    elif y >= 0:
                        corners |= 1 << (y * 10 + x)
                poses.append((cells, corners, out))
    return poses


def reverse_t(endpoints, poses):
    candidates = defaultdict(set)
    for target in endpoints:
        bottom = rows(target)[-2:]
        for full in combinations(range(4), 2):
            other = iter(bottom)
            filled = pack([FULL if i in full else next(other) for i in range(4)])
            for t, corners, off in poses:
                if t & filled != t or (filled & corners).bit_count() + off < 3:
                    continue
                if not all((t >> (10 * i)) & FULL for i in full):
                    continue
                candidates[filled ^ t, 6].add(target)
    return candidates


def scan(engine, candidates, rules, lines, full_t):
    result = defaultdict(dict)
    keys = list(candidates)
    for start in range(0, len(keys), 128):
        piece_boards = keys[start : start + 128]
        a = engine.enumerate(
            [rows(m) for m, p in piece_boards],
            [(p, 0, 1, 2, 3, 4, 5) for m, p in piece_boards],
            [4] * len(piece_boards),
            [-1] * len(piece_boards),
        )
        for i, (m, p) in enumerate(piece_boards):
            for j in range(a.offsets[i], a.offsets[i + 1]):
                if (
                    a.moves[j, 0]
                    or a.effects[j, 4]
                    or a.effects[j, 2] != lines
                    or (full_t and a.moves[j, -1] != 2)
                ):
                    continue
                if a.boards[j, :-4].any():
                    continue
                target = pack(a.boards[j])
                if target not in candidates[m, p]:
                    continue
                k = tuple(lock_keys(a.keys[j].tolist()))
                after, n, spin, _ = move_board(rows(m), p, p, k, rules)
                assert (
                    pack(after) == target and n == lines and (not full_t or spin == 2)
                )
                result[m].setdefault((p, target), k)
    return result


def dump_arcs(graph):
    return [
        [before, p, after, keys]
        for before, row in sorted(graph.items())
        for (p, after), keys in sorted(row.items())
    ]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rules = shapes_and_kicks()
    engine = load_rollout()
    pieces = tiles(rules[0])
    poses = t_poses(rules[0])
    box = (FULL | (FULL << 10)) << 20
    candidates = {
        (box ^ tile, p): {0}
        for p, options in pieces.items()
        for tile in options
        if tile & ~box == 0 and tile & (FULL << 20) and tile & (FULL << 30)
    }
    pc = scan(engine, candidates, rules, 2, False)
    out = dict(
        control_sha256=sha256(args.control.read_bytes()).hexdigest(),
        pc=dump_arcs(pc),
        tsd=[],
        builds=[],
    )
    control = json.loads(args.control.read_bytes())
    end = set(pc)
    for n in range(4):
        proposed = reverse_t(end, poses)
        tsd = scan(engine, proposed, rules, 2, True)
        if n == 0:
            assert {
                (x["before"], 6, x["after_t"], tuple(x["t_keys"]))
                for x in control["routes"]
            } == {(b, p, a, k) for b, p, a, k in dump_arcs(tsd)}
        out["tsd"].append(dump_arcs(tsd))
        print(
            "after T builds",
            n,
            "end states",
            len(end),
            "T candidates",
            len(proposed),
            "T actions",
            len(out["tsd"][-1]),
            flush=True,
        )
        if n == 3:
            break
        candidates = defaultdict(set)
        for after in end:
            for p, options in pieces.items():
                for tile in options:
                    if tile & after == tile:
                        candidates[after ^ tile, p].add(after)
        builds = scan(engine, candidates, rules, 0, False)
        out["builds"].append(dump_arcs(builds))
        end = set(builds)
    packed = json.dumps(out, separators=(",", ":")).encode() + b"\n"
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(packed, mtime=0))


if __name__ == "__main__":
    main()
