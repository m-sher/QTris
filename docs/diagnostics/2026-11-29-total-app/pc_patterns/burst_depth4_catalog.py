"""Compile wildcard terminal burst paths from frequent development depth-four boards."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, score, seed_draws, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_tsd_pc2 import pack, rows, tiles
from terminal_tsd_pc2_atlas import stock
from tsd_discovery_overlay import build_prefixes, reflect
from tsd_pc2_flexible_tapes import Flexible


MIRROR = (0, 1, 3, 2, 4, 7, 6, 5)


def origins(game, rules=None):
    trace = game["trajectory"]
    raw = tuple(PIECES.index(x) for x in seed_draws(game["seed"], len(trace) + 9))
    cursor = 0
    for i, event in enumerate(trace):
        h = event["pieces_before"][1]
        if (
            i
            and i + 10 <= len(trace)
            and h
            and trace[i - 1]["effect"][0] >= 4
            and not any(trace[i - 1]["board"])
        ):
            window = trace[i : i + 4]
            board = window[-1]["board"]
            if (
                not any(board[:-4])
                and sum(b.bit_count() for b in board) == 16
                and not any(r["effect"][2] or r["effect"][4] for r in window)
            ):
                mask = pack(board)
                held = h
                placed = []
                physical = [0] * 40
                for j, observed in enumerate(window):
                    assert observed["pieces_before"] == [
                        raw[cursor + j],
                        held,
                        *raw[cursor + j + 1 : cursor + j + 6],
                    ]
                    active = raw[cursor + j]
                    keys = lock_keys(observed["keys"])
                    piece = held if keys[0] == 1 else active
                    if rules is not None:
                        physical, lines, _, _ = move_board(
                            physical, active, held, keys, rules
                        )
                        assert not lines and physical == observed["board"]
                    if keys[0] == 1:
                        held = active
                    placed.append(piece)
                yield i, mask, tuple(placed)
        cursor += 1 + int(event["keys"][0] == 1 and not h)


def geometry(atlas, anchors, rules):
    lengths = {tuple(s) for s in atlas["targets"]}
    targets = [set() for _ in range(9)]
    for section in atlas["arcs"]:
        lines = tuple(section["lines"])
        if lines in lengths:
            targets[10 - len(lines)].update(row[0] for row in section["actions"])
    footprints = sorted({t for p in tiles(rules[0]).values() for t in p})
    by_square = defaultdict(list)
    for tile in footprints:
        cells = tile
        while cells:
            first = cells & -cells
            by_square[first].append(tile)
            cells ^= first

    @lru_cache(maxsize=262144)
    def tileable(gap):
        return not gap or any(
            tile & gap == tile and tileable(gap ^ tile)
            for tile in by_square[gap & -gap]
        )

    @lru_cache(maxsize=131072)
    def remainders(gap):
        if not gap:
            return (0,)
        out = {gap}
        tiles_seen = set()
        cells = gap
        while cells:
            first = cells & -cells
            cells ^= first
            for tile in by_square[first]:
                if tile & gap != tile or tile in tiles_seen:
                    continue
                tiles_seen.add(tile)
                rest = gap ^ tile
                if tileable(rest):
                    out.update(remainders(rest))
        return tuple(sorted(out))

    layers = [set() for _ in range(9)]
    terminals = [set() for _ in range(9)]
    counts = {}
    for anchor in sorted(anchors):
        rows_seen = Counter()
        for d in (6, 7, 8):
            for target in targets[d]:
                if anchor & target != anchor:
                    continue
                rows_seen[f"contained{d}"] += 1
                gap = target ^ anchor
                if not tileable(gap):
                    continue
                rows_seen[f"tileable{d}"] += 1
                terminals[d].add(target)
                for rest in remainders(gap):
                    layers[d - rest.bit_count() // 4].add(target ^ rest)
        counts[anchor] = dict(rows_seen)
        print("geometry", anchor, counts[anchor], flush=True)
    return layers, terminals, counts


def no_clear_paths(layers, terminals, anchors):
    engine = load_rollout()
    front = set(anchors)
    arcs = [set() for _ in range(8)]
    terminal_hit = [set() for _ in range(9)]
    for d in range(4, 8):
        following = set()
        pairs = [(b, p) for b in sorted(front) for p in range(1, 8)]
        for start in range(0, len(pairs), 128):
            chunk = pairs[start : start + 128]
            batch = engine.enumerate(
                [rows(m) for m, p in chunk],
                [(p, p, 1, 2, 3, 4, 5) for m, p in chunk],
                [4] * len(chunk),
                [-1] * len(chunk),
            )
            for i, (m, p) in enumerate(chunk):
                shortest = {}
                for j in range(batch.offsets[i], batch.offsets[i + 1]):
                    if batch.effects[j, 4] or batch.effects[j, 2]:
                        continue
                    after = pack(batch.boards[j])
                    if after not in layers[d + 1] or batch.boards[j, :-4].any():
                        continue
                    path = tuple(lock_keys(batch.keys[j].tolist()))
                    old = shortest.get(after)
                    if old is None or (len(path), path) < (len(old), old):
                        shortest[after] = path
                for after, path in shortest.items():
                    arcs[d].add((d, m, after, p, 0, 0, path))
                    following.add(after)
        front = following
        terminal_hit[d + 1] = front & terminals[d + 1]
        print("native builds", d + 1, len(front), len(arcs[d]), flush=True)
    keep = set()
    result = set()
    for d in reversed(range(4, 8)):
        keep.update(terminal_hit[d + 1])
        additions = {edge for edge in arcs[d] if edge[2] in keep}
        result.update(additions)
        keep = {edge[1] for edge in additions}
    return result, terminal_hit


def clear_paths(atlas, terminal_hit):
    goals = {tuple(s) for s in atlas["targets"]}
    active = defaultdict(set)
    for seq in goals:
        active[seq] = set(terminal_hit[10 - len(seq)])
    out = {}
    for group in sorted(atlas["arcs"], key=lambda g: -len(g["lines"])):
        seq = tuple(group["lines"])
        lines = seq[0]
        for b, p, a, spin, keys in group["actions"]:
            if b not in active[seq]:
                continue
            _, base, difficult = score(lines, spin, a == 0, 4, -1)
            assert difficult and bool(a) == (len(seq) > 1)
            signature = (10 - len(seq), b, a, p, lines, base)
            path = tuple(keys)
            old = out.get(signature)
            if old is None or (len(path), path) < (len(old), old):
                out[signature] = path
            active[seq[1:]].add(a)
    return {(*key, path) for key, path in out.items()}


def check(records, rules):
    for depth, before, after, piece, lines, base, keys in records:
        board, n, spin, swap = move_board(rows(before), piece, piece, keys, rules)
        assert board == rows(after) and n == lines and not swap
        assert 1 <= len(keys) <= 15 and keys[-1] == 10
        assert all(2 <= k <= 9 for k in keys[:-1])
        _, expected, difficult = score(lines, spin, not after, 4, -1)
        assert base == expected and (not lines or difficult)
        assert (after == 0) == (depth == 9)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()
    if args.output.exists() or args.limit < 1:
        p.error("Use a fresh output and at least one origin class")
    atlas = args.atlas.read_bytes()
    rules = shapes_and_kicks()
    samples = defaultdict(list)
    inputs = {}
    seeds = set()
    for path in sorted(args.sources):
        raw = path.read_bytes()
        inputs[path.name] = sha256(raw).hexdigest()
        for g in json.loads(raw)["episodes"]:
            if g["seed"] in seeds:
                p.error("Discovery seed repeated")
            seeds.add(g["seed"])
            for _, mask, inventory in origins(g, rules):
                samples[min(mask, reflect(mask))].append((mask, inventory))
    ranked = sorted(samples, key=lambda k: (-len(samples[k]), k))[: args.limit]
    anchors = {x for m in ranked for x in (m, reflect(m))}
    registry = {
        (m, stock(pieces))
        for key in ranked
        for mask, bag in samples[key]
        for m, pieces in ((mask, bag), (reflect(mask), tuple(MIRROR[p] for p in bag)))
    }
    family = Flexible(dict(pc=[], tsd=[], builds=[]), rules)
    prefix, _, finished = build_prefixes({(4, m, inv) for m, inv in registry}, family)
    assert len(finished) == len(registry)
    prefix_records = {
        (d, *edge, k) for d, fields in prefix.items() for edge, k in fields.items()
    }
    document = json.loads(gzip.decompress(atlas))
    layers, terminals, geo = geometry(document, anchors, rules)
    build, terminal_hit = no_clear_paths(layers, terminals, anchors)
    scoring = clear_paths(document, terminal_hit)
    check(prefix_records | build | scoring, rules)
    result = dict(
        atlas_sha256=sha256(atlas).hexdigest(),
        sources=inputs,
        seeds=sorted(seeds),
        discovery=dict(
            eligible=sum(map(len, samples.values())),
            distinct=len(samples),
            ranked=[[m, len(samples[m])] for m in ranked],
            anchors=sorted(anchors),
            registered_inventories=len(registry),
        ),
        geometry=geo,
        layers={d: len(layers[d]) for d in range(4, 9)},
        terminals={d: len(terminal_hit[d]) for d in (6, 7, 8)},
        prefix_records=sorted(prefix_records),
        suffix_records=sorted(build | scoring),
    )
    with args.output.open("xb") as f:
        f.write(
            gzip.compress(
                (json.dumps(result, separators=(",", ":")) + "\n").encode(), mtime=0
            )
        )
    print("records", len(prefix_records), len(build), len(scoring), flush=True)


if __name__ == "__main__":
    main()
