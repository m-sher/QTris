"""Search visible suffixes of observed high-credit, stock-neutral non-PC windows."""

import argparse
from collections import Counter
import ctypes
from functools import partial
from pathlib import Path

import numpy as np

from chain_audit import shapes_and_kicks
from combo_refill_play import fixture
from known_book_keycheck import core
from pc10_early_pc5 import draw_positions, output, read, replay
from recurrent35 import stock
from retro_retile_closure import digest


def bind(path, horizon=6):
    lib = ctypes.CDLL(str(path.resolve()))
    fn = lib.stock_neutral_finish if horizon == 6 else lib.stock_neutral_finish_horizon

    def ar(kind, n):
        return np.ctypeslib.ndpointer(dtype=kind, ndim=n, flags="C_CONTIGUOUS")

    fn.argtypes = [
        ar(np.uint16, 1),
        ar(np.int32, 1),
        *([ctypes.c_int] * 7),
        ar(np.int32, 1),
        ar(np.uint16, 2),
        ar(np.int32, 2),
        ar(np.int32, 1),
        ar(np.int8, 2),
    ]
    fn.restype = ctypes.c_int
    if horizon == 6:
        return fn
    if not 7 <= horizon <= 14:
        raise ValueError("Expected a seven- to fourteen-lock extended search")
    fn.argtypes = [ctypes.c_int, *fn.argtypes]
    bound = partial(fn, horizon)
    bound.horizon = horizon
    return bound


def step(fn, before, raw, rows, need, end_hold, cap):
    horizon = getattr(fn, "horizon", 6)
    if len(raw) < horizon:
        raise ValueError("Insufficient pieces for the requested horizon")
    _, board, b, c, pieces, _ = before
    hand = pieces[1]
    assert tuple(raw[:6]) == (pieces[0], *pieces[2:])
    keys = np.zeros((horizon, 15), np.int8)
    holds = np.zeros(horizon, np.int32)
    boards = np.zeros((horizon, 40), np.uint16)
    effects = np.zeros((horizon, 5), np.int32)
    stats = np.zeros(2, np.int32)
    st = fn(
        np.asarray(board, np.uint16),
        np.array(raw[:horizon], np.int32),
        hand,
        b,
        c,
        rows,
        need,
        end_hold,
        cap,
        stats,
        boards,
        effects,
        holds,
        keys,
    )
    if st == -1:
        raise ValueError("Invalid native finish query")
    seq = (
        [
            dict(
                board=bo.tolist(),
                effect=ef.tolist(),
                keys=ks[ks != 11].tolist(),
                hold=int(h),
            )
            for bo, ef, ks, h in zip(boards, effects, keys, holds, strict=True)
        ]
        if st == 1
        else []
    )
    return st, stats.tolist(), seq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--node-cap", type=int, default=150000)
    p.add_argument("--all-prefixes", action="store_true")
    args = p.parse_args()
    rules = shapes_and_kicks()
    env = core()
    fn = bind(args.library)
    results = []
    census = Counter()
    for path in args.sources:
        for g in read(path)["episodes"]:
            roots, raw, cursors = draw_positions(g, rules)
            tr = g["trajectory"]
            for i in range(1, len(tr) - 34):
                w = tr[i : i + 35]
                before = roots[i]
                if (
                    before[2] < 4
                    or not any(before[1])
                    or any(
                        not any(s["board"])
                        for s in (w[:29] if args.all_prefixes else w)
                    )
                ):
                    continue
                if not args.all_prefixes and stock(before[1]) != stock(w[-1]["board"]):
                    continue
                base = sum(z["effect"][3] for z in w) + w[-1]["effect"][0] - before[2]
                census[base] += 1
                if not args.all_prefixes and base < 38:
                    continue
                f = i + 29
                earned = sum(z["effect"][3] for z in w[:29]) + roots[f][2] - before[2]
                rows = 14 - sum(z["effect"][2] for z in w[:29])
                if not 0 <= rows <= 24:
                    continue
                row = dict(
                    seed=g["seed"],
                    start=i + 1,
                    original=base,
                    need=42 - earned,
                    rows=rows,
                    arms={},
                )
                for arm, h in (("same_hold", before[4][1]), ("any_hold", 0)):
                    st, (nodes, upper), seq = step(
                        fn,
                        roots[f],
                        raw[cursors[f] :],
                        rows,
                        42 - earned,
                        h,
                        args.node_cap,
                    )
                    evidence = dict(status=st, nodes=nodes, relaxed=upper)
                    if seq:
                        prefix = [
                            dict(board=z["board"], effect=z["effect"], keys=z["keys"])
                            for z in tr[:f]
                        ]
                        assert (
                            replay(
                                env,
                                g["seed"],
                                fixture(raw, 0, -1, -1),
                                raw,
                                [*prefix, *seq],
                                [0] * 40,
                                rules,
                            )
                            == f + 6
                        )
                        final = seq[-1]
                        generated = sum(z["effect"][3] for z in [*w[:29], *seq])
                        bank = final["effect"][0] - before[2]
                        assert (
                            stock(final["board"]) == stock(before[1])
                            and generated + bank >= 42
                        )
                        evidence.update(
                            generated=generated,
                            bank_gain=bank,
                            hold=final["hold"],
                            keys=[z["keys"] for z in seq],
                            verified_prefix=f + 6,
                        )
                    row["arms"][arm] = evidence
                    if seq:
                        break
                results.append(row)
            print(
                path.name,
                g["seed"],
                len(results),
                sum(any(v["status"] == 1 for v in r["arms"].values()) for r in results),
                flush=True,
            )
    output(
        args.out,
        dict(
            inputs={p.name: digest(p) for p in args.sources},
            library_sha256=digest(args.library),
            node_cap=args.node_cap,
            census=dict(census),
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
