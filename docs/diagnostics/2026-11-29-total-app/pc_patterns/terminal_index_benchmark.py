"""Compare the exact public repair search with a geometric terminal-word index."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import ctypes
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from column_pc_repair import ColumnPC


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def install(library, folder, max_depth=3, fold_bits=0, stream=None, physical=False):
    api = ctypes.CDLL(str(library.resolve()))
    register = api.terminal_fold_set if fold_bits else api.terminal_index_set
    register.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    if fold_bits:
        register.argtypes = [ctypes.c_int, *register.argtypes]
    register.restype = ctypes.c_int if fold_bits else None
    layers = {}
    widths = np.array((0, 1, 7, 43), dtype=np.uint32)
    stem = "physical" if physical else "compact"
    for group, height, depths in ((2, 6, (1, 2)), (3, 6 if physical else 4, (3,))):
        if min(depths) > max_depth or (group == 3 and stream is not None):
            continue
        packed = np.memmap(
            folder / f"{stem}{group}",
            mode="r",
            dtype=[("board", "<u8"), ("depth", "u1"), ("misc", "u1", 3)],
        )
        words = np.memmap(folder / f"{stem}words{group}", mode="r", dtype=np.uint8)
        offsets = np.cumsum(widths[packed["depth"]], dtype=np.uint64)
        assert offsets[-1] == words.size
        for depth in depths:
            if depth > max_depth:
                continue
            width = widths[depth]
            select = np.flatnonzero(packed["depth"] == depth)
            matrices = np.empty((len(select), width), np.uint8)
            boards = np.ascontiguousarray(packed["board"][select])
            assert (boards[:-1] < boards[1:]).all()
            for start in range(0, len(boards), 16384):
                sl = slice(start, start + 16384)
                index = offsets[select[sl]] - width
                matrices[sl] = words[index[:, None] + np.arange(width, dtype=np.uint64)]
            layers[depth] = (boards, matrices)
            params = (len(boards), boards.ctypes.data, matrices.ctypes.data)
            if fold_bits:
                assert (
                    register(
                        depth, height, min(fold_bits, (0, 8, 16, 26)[depth]), *params
                    )
                    == 0
                )
                layers[depth] = (range(len(boards)), None)
            else:
                register(depth, height, *params)
    if stream is not None:
        table = np.memmap(stream, mode="r", dtype="<u8")
        magic, height, bits, transitions = map(int, table[:4])
        assert magic == 0x5154524953463031 and 4 <= height <= 6 and 1 <= bits <= 26
        assert transitions > 0 and len(table) == 4 + 2 * (1 << bits)
        register_map = api.terminal_fold_map
        register_map.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        register_map.restype = ctypes.c_int
        assert register_map(3, height, bits, table[4:].ctypes.data) == 0
        layers[3] = (range(0), table)
    if hasattr(api, "terminal_prefix_init"):
        api.terminal_prefix_init()
    return layers


def cases(source, origins):
    for arm, gg in origins["arms"].items():
        for g, origin in zip(source[arm], gg, strict=True):
            assert g["seed"] == origin["seed"]
            for r in origin["roots"]:
                index = r["lock"] + 3
                e = g["trajectory"][index]
                prior = g["trajectory"][index - 1]
                active, hand, *preview = e["pieces_before"]
                target = max(0, 12 - r["sunk"])
                yield (
                    dict(arm=arm, seed=g["seed"], index=index, target=target),
                    (prior["board"], (active, *preview), hand, *prior["effect"][:2]),
                )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("origins", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--budget", type=float, default=600)
    p.add_argument("--variant", default="guarded")
    p.add_argument("--fold-bits", type=int, default=0)
    p.add_argument("--stream", type=Path)
    p.add_argument("--physical", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    folder = args.folder
    ref = folder / "control.so"
    alternative = folder / (args.variant + ".so")
    loaded = install(
        alternative, folder, args.depth, args.fold_bits, args.stream, args.physical
    )
    solvers = dict(ordinary=ColumnPC(ref), filtered=ColumnPC(alternative))
    sources = (args.source, args.origins, ref, alternative)
    result = dict(
        hashes={x.name: digest(x) for x in sources},
        counts={d: len(a) for d, (a, _) in loaded.items()},
        budget=args.budget,
        fold_bits=args.fold_bits,
        stream_sha256=digest(args.stream) if args.stream else None,
        rows=[],
    )
    raw = json.loads(args.source.read_bytes())
    origin = json.loads(args.origins.read_bytes())
    for i, (label, state) in enumerate(cases(raw, origin)):
        pair = {}
        for name in ("ordinary", "filtered") if i % 2 else ("filtered", "ordinary"):
            solver = solvers[name]
            ans = solver.solve(
                *state,
                locks=6,
                min_credit=label["target"],
                deadline=perf_counter() + args.budget / 1000,
                max_nodes=10_000_000,
            )
            pair[name] = dict(
                status=ans.status,
                best=ans.best_credit,
                ms=ans.milliseconds,
                nodes=ans.nodes,
                keys=[list(s.keys) for s in ans.plan.steps] if ans.plan else None,
            )
        if all(v["status"] not in {"deadline", "nodes"} for v in pair.values()):
            assert all(
                pair["filtered"][k] == pair["ordinary"][k]
                for k in ("status", "best", "keys")
            ), (label, pair)
        result["rows"].append(dict(**label, results=pair))
        if i % 50 == 0:
            print(
                i + 1,
                Counter(r["results"]["filtered"]["status"] for r in result["rows"]),
                flush=True,
            )
    with args.output.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
