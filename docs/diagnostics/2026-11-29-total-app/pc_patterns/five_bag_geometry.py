"""Search full public bags on naturally reached boards for the 35-lock schedule."""

import argparse
from collections import Counter
import ctypes
from hashlib import sha256
from pathlib import Path

import numpy as np

from chain_audit import shapes_and_kicks
from combo_refill_play import fixture, full, natural_origins
from five_bag_schedule import schedules
from known_book_keycheck import core
from pc10_early_pc5 import output, read, replay
from retro_retile_closure import digest


def solver(library):
    fn = ctypes.CDLL(str(library.resolve())).five_bag_geometry

    def arr(kind, ndim):
        return np.ctypeslib.ndpointer(dtype=kind, ndim=ndim, flags="C_CONTIGUOUS")

    fn.argtypes = [
        arr(np.uint16, 1),
        arr(np.int32, 1),
        arr(np.int32, 1),
        *([ctypes.c_int] * 4),
        arr(np.int32, 1),
        arr(np.uint16, 2),
        arr(np.int32, 2),
        arr(np.int32, 1),
        arr(np.int8, 2),
    ]
    fn.restype = ctypes.c_int
    return fn


def solve(fn, board, bag, root, sequence, cap):
    bits = np.asarray(board, np.uint16)
    raw = np.asarray(bag, np.int32)
    pattern = np.array([".NTD".index(c) for c in sequence], np.int32)
    boards = np.zeros((7, 40), np.uint16)
    effects = np.zeros((7, 5), np.int32)
    keys = np.zeros((7, 15), np.int8)
    holds = np.zeros(7, np.int32)
    stats = np.zeros(2, np.int32)
    result = fn(
        bits,
        raw,
        pattern,
        root["hold"],
        root["bank"],
        root["combo"],
        cap,
        stats,
        boards,
        effects,
        holds,
        keys,
    )
    if result not in (-2, 0, 1, 2):
        raise RuntimeError(result)
    steps = []
    if result == 1:
        for i in range(7):
            steps.append(
                dict(
                    board=boards[i].tolist(),
                    effect=effects[i].tolist(),
                    hold=int(holds[i]),
                    keys=keys[i][keys[i] != 11].tolist(),
                )
            )
    return result, stats.tolist(), steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--roots-per-game", type=int, default=2)
    parser.add_argument("--node-cap", type=int, default=25000)
    parser.add_argument(
        "--cases", nargs="+", choices=("B", "S", "X"), default=["B", "S", "X"]
    )
    args = parser.parse_args()
    fn, env, rules = solver(args.library), core(), shapes_and_kicks()
    rows = []
    for source in args.sources:
        for seed, (trace, raw, roots) in natural_origins(
            read(source), scored=True
        ).items():
            viable = [
                r
                for r in roots
                if r["cursor"] % 7 == 0
                and r["stock"] > 22
                and r["index"] + 7 <= len(trace)
            ]
            viable.sort(
                key=lambda r: sha256(
                    f"five-bag-geometry-v1/{seed}/{r['index']}".encode()
                ).digest()
            )
            for root in viable[: args.roots_per_game]:
                at = root["cursor"]
                shown = trace[root["index"]]["pieces_before"]
                six = (shown[0], *shown[2:])
                missing = set(range(1, 8)) - set(six)
                assert len(missing) == 1
                bag = (*six, missing.pop())
                assert bag == tuple(raw[at : at + 7])
                board = full(root["bits"])
                row = dict(
                    seed=seed,
                    lock=root["index"] + 1,
                    bank=root["bank"],
                    combo=root["combo"],
                    hold=root["hold"],
                    stock=root["stock"],
                    bag=bag,
                    cases={},
                )
                for case in args.cases:
                    counts = Counter()
                    deepest = 0
                    for sequence in schedules(case, False):
                        status, (nodes, depth), steps = solve(
                            fn, board, bag, root, sequence, args.node_cap
                        )
                        counts[
                            {-2: "inventory", 0: "exhausted", 1: "found", 2: "capped"}[
                                status
                            ]
                        ] += 1
                        deepest = max(deepest, depth)
                        if steps:
                            tail = raw[at:]
                            assert (
                                replay(
                                    env,
                                    seed,
                                    fixture(
                                        tail, root["hold"], root["bank"], root["combo"]
                                    ),
                                    tail,
                                    steps,
                                    board,
                                    rules,
                                )
                                == 7
                            )
                            credit = (
                                sum(s["effect"][3] for s in steps)
                                + steps[-1]["effect"][0]
                                - root["bank"]
                            )
                            assert (
                                credit >= {"B": 14, "S": 4, "X": 6}[case]
                                and steps[-1]["hold"] == root["hold"]
                            )
                            row["cases"][case] = dict(
                                sequence=sequence,
                                credit=credit,
                                keys=[s["keys"] for s in steps],
                            )
                            break
                    row["cases"].setdefault(case, {}).update(
                        counts=dict(counts), deepest=deepest
                    )
                rows.append(row)
            print(source.name, seed, len(rows), flush=True)
    output(
        args.output,
        dict(
            inputs={s.name: digest(s) for s in args.sources},
            library_sha256=digest(args.library),
            roots_per_game=args.roots_per_game,
            node_cap=args.node_cap,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
