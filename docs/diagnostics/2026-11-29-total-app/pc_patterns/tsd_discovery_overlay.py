"""Compile all playable build orders for earlier double setups found on discovery tapes."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import pack, rows
from terminal_tsd_pc2_atlas import stock, unit
from tsd_pc2_flexible_tapes import Flexible


def reflect(m):
    return pack([int(f"{r:010b}"[::-1], 2) for r in rows(m)[-4:]])


def build_prefixes(selected, family):
    pools = defaultdict(dict)

    def add(depth, before, after, p, lines, base, keys):
        keys = tuple(keys)
        k = (before, after, p, lines, base)
        old = pools[depth].get(k)
        if old is None or (len(keys), keys) < (len(old), old):
            pools[depth][k] = tuple(keys)

    @lru_cache(maxsize=None)
    def visit(target, m, inv):
        if not inv:
            return target == m
        any_path = False
        for p in range(1, 8):
            if not (inv & (15 * unit(p))):
                continue
            remaining = inv - unit(p)
            for end, keys in family.family.build_moves(m, p).items():
                if end & ~target or not family.cover(target ^ end, remaining):
                    continue
                if visit(target, end, remaining):
                    add(m.bit_count() // 4, m, end, p, 0, 0, keys)
                    any_path = True
        return any_path

    physical = {x for x in sorted(selected) if visit(x[1], 0, x[2])}
    return pools, add, physical


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("panels", nargs="+", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    atlas = json.loads(gzip.decompress(args.atlas.read_bytes()))
    rules = shapes_and_kicks()
    family = Flexible(dict(pc=[], tsd=[], builds=[]), rules)
    corpus = {}
    seeds = set()
    mirror = [0, 1, 3, 2, 4, 7, 6, 5]
    selected = set()
    for path in args.panels:
        payload = path.read_bytes()
        source = json.loads(payload)
        assert (
            source["atlas_sha256"] == sha256(args.atlas.read_bytes()).hexdigest()
            and len(source["arms"]["episodes"]) == 8
        )
        corpus[path.name] = sha256(payload).hexdigest()
        for game in source["arms"]["episodes"]:
            assert game["seed"] not in seeds
            seeds.add(game["seed"])
            for r in game["entries"]:
                for time, w in r["options"].items():
                    time = int(time)
                    if time == 9:
                        continue
                    h = r["hold"]
                    pieces = []
                    for i, keys in enumerate(w["keys"][: time - 1]):
                        active = r["raw"][i]
                        pieces.append(h if keys[0] == 1 else active)
                        if keys[0] == 1:
                            h = active
                    m = w["target"]
                    selected.add((time, m, stock(pieces)))
                    selected.add((time, reflect(m), stock(mirror[p] for p in pieces)))
    pools, add, physical = build_prefixes(selected, family)
    active = defaultdict(set)
    for d in range(1, 4):
        targets = {m for t, m, _ in physical if t == 9 - d}
        for before, p, after, keys in atlas["tsd"][d]:
            if before in targets:
                add(8 - d, before, after, p, 2, 5, keys)
                active[d].add(after)
    for d in (3, 2, 1):
        for b, p, a, keys in atlas["builds"][d - 1]:
            if b in active[d]:
                add(9 - d, b, a, p, 0, 0, keys)
                active[d - 1].add(a)
    for b, p, a, keys in atlas["pc"]:
        if b in active[0]:
            add(9, b, a, p, 2, 6, keys)
    records = []
    for d, layer in sorted(pools.items()):
        for (b, a, p, lines, base), keys in sorted(layer.items()):
            board, n, spin, swap = move_board(rows(b), p, p, keys, rules)
            assert board == rows(a) and n == lines and not swap
            if n and a:
                assert spin == 2
            records.append((d, b, a, p, lines, base, keys))
    out = dict(
        discovery=corpus,
        seeds=sorted(seeds),
        atlas_sha256=sha256(args.atlas.read_bytes()).hexdigest(),
        selected=sorted(selected),
        physical=sorted(physical),
        records=records,
    )
    with args.output.open("xb") as stream:
        stream.write(
            gzip.compress(
                json.dumps(out, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )
    print(len(selected), len(physical), len(records), flush=True)


if __name__ == "__main__":
    main()
