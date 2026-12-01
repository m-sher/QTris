"""Retile the complete unscored prefix of existing warm PC10 positions."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from retro_bridges import board_bytes, enumerate_edges, full_board
from retro_close import audit_edges, load_overlay
from retro_merge import MergedBook, checked_edge
from retro_reentry import load_rollout
from tsd_pc2 import tiles


def mask(rows):
    return sum(word << (10 * y) for y, word in enumerate(reversed(rows)))


def rows(mask):
    return tuple(
        (mask >> (10 * y)) & 1023
        for y in reversed(range((mask.bit_length() + 9) // 10))
    )


def prefix_layers(targets, depth):
    options = [[] for _ in range(40)]
    for tile in tiles(4):
        for cell in range(40):
            if tile.occupancy & (1 << cell):
                options[cell].append(tile.occupancy)

    @lru_cache(100_000)
    def covers(board):
        if not board:
            return [()]
        first = (board & -board).bit_length() - 1
        return [
            (tile, *suffix)
            for tile in options[first]
            if tile & board == tile
            for suffix in covers(board ^ tile)
        ]

    layers = [{0}] + [set() for _ in range(depth)]
    count = 0
    for board in targets:
        for cover in covers(board):
            count += 1
            layers[depth].add(board)
            for length in range(1, depth):
                for subset in combinations(cover, length):
                    candidate = sum(subset)
                    if all(
                        tile & 1023 or (tile >> 10) & (candidate ^ tile)
                        for tile in subset
                    ):
                        layers[length].add(candidate)
    return layers, count


def scan(book, depth):
    original = set(book.nodes)
    targets = [
        mask(r)
        for k, r in original
        if k == depth and len(r) <= 4 and mask(r).bit_count() == 4 * k
    ]
    layers, tilings = prefix_layers(targets, depth)
    metrics = dict(
        targets=len(targets),
        tilings=tilings,
        candidate_boards=list(map(len, layers)),
        layers=[],
    )
    print(metrics, flush=True)
    engine = load_rollout()
    reachable = {0}
    proposals = {}
    for level in range(depth):
        starts = sorted(reachable)
        words = np.array([full_board(rows(b)) for b in starts], dtype=np.uint16)
        dests = {board_bytes(rows(b)): b for b in layers[level + 1]}
        reachable = set()
        found = {}
        counts = Counter()
        for out, (idx, piece, hold, lines, attack), keys in enumerate_edges(
            engine, words, list(range(len(starts))), dests.__contains__, 4, 12, counts
        ):
            assert lines == attack == 0
            dest = dests[out]
            reachable.add(dest)
            edge = starts[idx], piece, hold, dest
            if edge not in found or (len(keys), keys) < (len(found[edge]), found[edge]):
                found[edge] = keys
        proposals[level] = found
        stats = dict(
            level=level, inputs=len(starts), reachable=len(reachable), edges=len(found)
        )
        print(stats, flush=True)
        metrics["layers"].append(stats)
    additions = []
    for level in reversed(range(depth)):
        previous = set()
        for (source, piece, hold, dest), keys in proposals[level].items():
            if dest not in reachable:
                continue
            previous.add(source)
            if (level, rows(source)) not in original or (
                level + 1,
                rows(dest),
            ) not in original:
                additions.append((level, source, piece, hold, dest, keys))
        reachable = previous
    return sorted(additions), metrics


def apply(book, additions):
    old = book.nodes
    new = {(depth, rows(source)) for depth, source, *_ in additions}
    new.update((depth + 1, rows(dest)) for depth, _, _, _, dest, _ in additions)
    book.nodes = tuple(sorted(set(old) | new))
    index = {node: number for number, node in enumerate(book.nodes)}
    remap = [index[n] for n in old]
    edges = {
        (remap[source], piece, held): {(remap[d], n, a): k for (d, n, a), k in e}
        for (source, piece, held), e in book.edges.items()
    }
    audited = []
    for depth, source, piece, held, dest, keys in additions:
        a, b = index[depth, rows(source)], index[depth + 1, rows(dest)]
        piece, held, n, att, path = checked_edge(
            (b, piece, held, 0, 0, keys), book.nodes[a], book.nodes[b]
        )
        group = edges.setdefault((a, piece, held), {})
        assert (b, n, att) not in group
        group[b, n, att] = path
        audited.append((a, piece, held, b, n, att, path))
    book.edges = {k: tuple(sorted(v.items())) for k, v in edges.items()}
    book.roots = tuple(remap[i] for i in book.roots)
    book.choices.cache_clear()
    book._scenario_cache.clear()
    return remap, audited


def load_prefix(book, path, book_sha, closure_sha):
    payload = json.loads(gzip.decompress(path.read_bytes()))
    if (payload["version"], payload["book_sha256"], payload["closure_sha256"]) != (
        1,
        book_sha,
        closure_sha,
    ):
        raise ValueError("The prefix was built for a different closed graph")
    return apply(book, payload["edges"])[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("book", "closure", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--depth", type=int, choices=[3, 4, 5], default=4)
    args = p.parse_args()
    start = perf_counter()
    source = args.book.read_bytes()
    digest = sha256(source).hexdigest()
    book = MergedBook(json.loads(source))
    load_overlay(book, args.closure, digest)
    added, metrics = scan(book, args.depth)
    before = len(book.nodes)
    _, edges = apply(book, added)
    metrics.update(
        added_nodes=len(book.nodes) - before,
        added_edges=len(edges),
        verified=audit_edges(book, edges, 20261130, 64),
        seconds=perf_counter() - start,
    )
    output = dict(
        version=1,
        book_sha256=digest,
        closure_sha256=sha256(args.closure.read_bytes()).hexdigest(),
        depth=args.depth,
        metrics=metrics,
        edges=added,
    )
    with args.output.open("xb") as f:
        f.write(
            gzip.compress(json.dumps(output, separators=(",", ":")).encode(), mtime=0)
        )
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
