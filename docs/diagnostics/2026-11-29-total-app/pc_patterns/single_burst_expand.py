"""Compile every native no-clear edge into the registered four-single burst family."""

from argparse import ArgumentParser
from ctypes import (
    CDLL,
    CFUNCTYPE,
    POINTER,
    byref,
    c_bool,
    c_int,
    c_int64,
    c_size_t,
    c_uint16,
    c_uint64,
    c_void_p,
)
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_audit import score, shapes_and_kicks
from terminal_tsd_pc2 import tiles


FORMAT = "single-burst-compact-v1"


def code(keys):
    return (len(keys) << 60) + sum(k << (56 - 4 * i) for i, k in enumerate(keys))


def decoded(word):
    word = int(word)
    return tuple((word >> (56 - 4 * i)) & 15 for i in range(word >> 60))


def footprints(shapes):
    indexed = np.zeros((8, 4, 40, 10), dtype=np.uint64)
    for p, options in shapes.items():
        for r, shape in enumerate(options):
            top = min(y for y, x in shape)
            bot = max(y for y, x in shape)
            left = min(x for y, x in shape)
            right = max(x for y, x in shape)
            for row in range(36 - top, 40 - bot):
                for col in range(-left, 10 - right):
                    indexed[p, r, row, col + left] = sum(
                        1 << ((row + dy - 36) * 10 + col + dx) for dy, dx in shape
                    )
    return indexed.ravel()


class Expander:
    def __init__(self, library, movement, shapes):
        dll = CDLL(str(library.resolve()))
        paths = CDLL(str(movement.resolve()))
        find = CFUNCTYPE(
            c_int,
            POINTER(c_uint16),
            c_int,
            c_int,
            c_int,
            c_bool,
            c_bool,
            c_int,
            c_void_p,
        )
        vec = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS")
        offsets = np.ctypeslib.ndpointer(dtype=np.uint32, ndim=1, flags="C_CONTIGUOUS")
        self.run = dll.single_burst_expand
        self.run.argtypes = [
            vec,
            c_size_t,
            vec,
            c_size_t,
            vec,
            offsets,
            vec,
            find,
            vec,
            c_size_t,
            POINTER(c_uint64),
        ]
        self.run.restype = c_int64
        self.find = find(("enumerate_lock_paths_c", paths))
        grouped = tiles(shapes)
        flat = []
        ranges = [0]
        for p in range(1, 8):
            flat.extend(grouped[p])
            ranges.append(len(flat))
        self.tiles = np.asarray(flat, np.uint64)
        self.ranges = np.asarray(ranges, np.uint32)
        self.poses = footprints(shapes)

    def layer(self, before, after):
        blocks = []
        calls = 0
        chunk = 1024
        out = np.empty((chunk * 128, 4), np.uint64)
        for i in range(0, len(before), chunk):
            src = before[i : i + chunk]
            actual = c_uint64()
            while True:
                n = self.run(
                    src,
                    len(src),
                    after,
                    len(after),
                    self.tiles,
                    self.ranges,
                    self.poses,
                    self.find,
                    out.ravel(),
                    len(out),
                    byref(actual),
                )
                if n != -2:
                    break
                out = np.empty((2 * len(out), 4), np.uint64)
            if n < 0:
                raise RuntimeError("Native placement enumeration hit its path limit")
            blocks.append(out[:n].copy())
            calls += actual.value
        return np.concatenate(blocks) if blocks else np.empty((0, 4), np.uint64), calls


def scoring(atlas, starts):
    actions = {tuple(group["lines"]): group["actions"] for group in atlas["arcs"]}
    active = set(map(int, starts))
    result = {}
    for depth in range(6, 10):
        edges = {}
        next_boards = set()
        for before, p, after, spin, keys in actions[(1,) * (10 - depth)]:
            if before not in active:
                continue
            _, base, difficult = score(1, spin, after == 0, 4, -1)
            assert difficult and (after == 0) == (depth == 9)
            effect = before, after, p, 1, base
            path = code(keys)
            edges[effect] = min(edges.get(effect, path), path)
            next_boards.add(after)
        result[f"d{depth}"] = np.asarray(
            [(*effect, keys) for effect, keys in sorted(edges.items())], np.uint64
        ).reshape(-1, 6)
        active = next_boards
    assert active == {0}
    return result


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("regions", "atlas", "library", "movement", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    src = args.regions.read_bytes()
    regions = json.loads(gzip.decompress(src))
    atlas_bytes = args.atlas.read_bytes()
    assert sha256(atlas_bytes).hexdigest() == regions["atlas_sha256"]
    engine = Expander(args.library, args.movement, shapes_and_kicks()[0])
    static = [np.asarray(layer, dtype=np.uint64) for layer in regions["sorted_layers"]]
    front = static[0]
    builds, metrics = [], []
    for depth, target in enumerate(static[1:]):
        started = perf_counter()
        edges, calls = engine.layer(front, target)
        builds.append(edges)
        front = np.unique(edges[:, 1])
        row = dict(depth=depth, states=len(front), edges=len(edges), native_pairs=calls)
        metrics.append(row)
        print(row, "seconds", perf_counter() - started, flush=True)
    suffix = scoring(json.loads(gzip.decompress(atlas_bytes)), front)
    live = np.unique(suffix["d6"][:, 0])
    assert np.array_equal(live, front)
    output = dict(suffix)
    for depth in range(5, -1, -1):
        raw = builds[depth]
        viable = raw[np.isin(raw[:, 1], live)]
        live = np.unique(viable[:, 0])
        output[f"d{depth}"] = np.column_stack(
            (viable[:, :3], np.zeros((len(viable), 2), np.uint64), viable[:, 3])
        )
        metrics[depth]["useful_edges"] = len(viable)
        metrics[depth]["useful_origins"] = len(live)
    assert live.tolist() == [0]
    for depth in range(6, 10):
        a = output[f"d{depth}"]
        metrics.append(
            dict(
                depth=depth, useful_edges=len(a), useful_origins=len(np.unique(a[:, 0]))
            )
        )
    report = dict(
        format=FORMAT,
        atlas_sha256=regions["atlas_sha256"],
        regions_sha256=sha256(src).hexdigest(),
        movement_sha256=sha256(args.movement.read_bytes()).hexdigest(),
        expansion_sha256=sha256(args.library.read_bytes()).hexdigest(),
        ground_targets=len(static[6]),
        physical_targets=len(front),
        layers=metrics,
    )
    output["meta"] = np.frombuffer(
        json.dumps(report, separators=(",", ":")).encode(), np.uint8
    )
    with args.output.open("xb") as f:
        np.savez_compressed(f, **output)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
