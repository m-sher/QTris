"""Count and register grounded cover ancestors of every lawful four-single burst."""

from argparse import ArgumentParser
from ctypes import CDLL, CFUNCTYPE, c_int, c_size_t, c_uint64
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from chain_audit import shapes_and_kicks
from retro_reentry import load_rollout
from terminal_burst_covers import CoverCounter, high_words, usable_stocks
from terminal_tsd_pc2 import pack, rows, tiles


SEQUENCE = (1, 1, 1, 1)
THRESHOLD = 16


def qualifying_targets(atlas, covers):
    actions = {tuple(layer["lines"]): layer["actions"] for layer in atlas["arcs"]}
    result = []
    support = high_words(SEQUENCE, actions)
    for board, words in support.items():
        high = {word for word, credit in words.items() if credit >= THRESHOLD}
        if not high:
            continue
        count = covers.count(board)
        if count:
            stocks = covers.stocks(board, count)
            if any(not stocks.isdisjoint(usable_stocks(6, word)) for word in high):
                result.append(board)
    return sorted(result)


class RegionBuilder:
    def __init__(self, library, covers, footprints):
        native = CDLL(str(library.resolve()))
        self.grounded = native.single_burst_grounded
        self.grounded.argtypes = [c_uint64]
        self.grounded.restype = c_int
        self.ancestors = native.single_burst_predecessors
        cover_function = CFUNCTYPE(c_uint64, c_uint64)
        vec = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS")
        self.ancestors.argtypes = [vec, c_size_t, vec, c_size_t, cover_function, vec]
        self.ancestors.restype = c_size_t
        self.covers = cover_function(("geometric_covers", covers.native))
        self.tiles = np.array(sorted(set(footprints)), dtype=np.uint64)

    def before(self, layer):
        parents = set()
        batch = 4096
        output = np.empty(batch * len(self.tiles), np.uint64)
        for start in range(0, len(layer), batch):
            chunk = np.array(layer[start : start + batch], dtype=np.uint64)
            n = self.ancestors(
                chunk, len(chunk), self.tiles, len(self.tiles), self.covers, output
            )
            parents.update(np.unique(output[:n]).tolist())
        return sorted(parents)


def edge_sample(layers):
    engine = load_rollout()
    rnd = Random(928)
    report = []
    for depth, (before, after) in enumerate(zip(layers, layers[1:], strict=False)):
        reachable = set(after)
        sample = rnd.sample(before, min(1024, len(before)))
        edges = 0
        pairs = [(m, p) for m in sample for p in range(1, 8)]
        for start in range(0, len(pairs), 128):
            chunk = pairs[start : start + 128]
            batch = engine.enumerate(
                [rows(m) for m, p in chunk],
                [(p, p, 1, 2, 3, 4, 5) for m, p in chunk],
                [4] * len(chunk),
                [-1] * len(chunk),
            )
            for i in range(len(chunk)):
                ends = {
                    pack(batch.boards[j])
                    for j in range(batch.offsets[i], batch.offsets[i + 1])
                    if not batch.effects[j, 2]
                    and not batch.effects[j, 4]
                    and not batch.boards[j, :-4].any()
                }
                edges += len(ends & reachable)
        record = dict(
            depth=depth,
            sample_states=len(sample),
            sample_edges=edges,
            estimate=round(edges * len(before) / len(sample)) if sample else 0,
        )
        report.append(record)
        print("edges", record, flush=True)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("atlas", "coverlib", "regionlib", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    data = args.atlas.read_bytes()
    atlas = json.loads(gzip.decompress(data))
    geometry = tiles(shapes_and_kicks()[0])
    covers = CoverCounter(args.coverlib, geometry)
    builder = RegionBuilder(
        args.regionlib,
        covers,
        (f for footprints in geometry.values() for f in footprints),
    )
    started = perf_counter()
    all_targets = qualifying_targets(atlas, covers)
    layer = [m for m in all_targets if builder.grounded(m)]
    print("targets", len(all_targets), len(layer), perf_counter() - started, flush=True)
    layers = [layer]
    for depth in range(5, -1, -1):
        began = perf_counter()
        layer = builder.before(layer)
        layers.append(layer)
        print("depth", depth, len(layer), perf_counter() - began, flush=True)
    layers.reverse()
    assert layers[0] == [0]
    estimate = edge_sample(layers)
    result = dict(
        atlas_sha256=sha256(data).hexdigest(),
        cover_sha256=sha256(args.coverlib.read_bytes()).hexdigest(),
        region_sha256=sha256(args.regionlib.read_bytes()).hexdigest(),
        threshold=THRESHOLD,
        sequence=SEQUENCE,
        legal_targets=len(all_targets),
        sorted_layers=layers,
        edges=estimate,
    )
    with args.output.open("xb") as f:
        f.write(
            gzip.compress(
                (json.dumps(result, separators=(",", ":")) + "\n").encode(), mtime=0
            )
        )


if __name__ == "__main__":
    main()
