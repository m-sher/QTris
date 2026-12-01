"""Compare a played lock with legal continuations through its public preview."""

import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from visible_survival_audit import Native, core, height, holes, real_replay, root
from visible_survival_audit import shapes_and_kicks


class PathQuery:
    def __init__(self, library):
        self.module = ct.CDLL(str(library.resolve()))
        self.query = self.module.visible_survival_path_c
        self.query.argtypes = [
            *([ct.c_void_p] * 2),
            *([ct.c_int] * 8),
            ct.c_double,
            ct.c_int64,
            ct.POINTER(ct.c_int64),
            *([ct.c_void_p] * 4),
        ]
        self.query.restype = ct.c_int

    def run(
        self,
        board,
        raw,
        hold,
        bank,
        combo,
        max_holes,
        preserve,
        ms,
        cap,
        *,
        min_rows=0,
        max_final_height=40,
    ):
        board = np.asarray(board, dtype=np.uint16)
        pieces = np.asarray(raw, dtype=np.int32)
        boards = np.empty((7, 40), dtype=np.uint16)
        effects = np.empty((7, 5), dtype=np.int32)
        keys = np.empty((7, 15), dtype=np.int8)
        holds = np.empty(7, dtype=np.int8)
        arrays = boards, effects, keys, holds
        nodes = ct.c_int64()
        start = perf_counter()
        status = self.query(
            board.ctypes.data,
            pieces.ctypes.data,
            len(pieces),
            hold,
            bank,
            combo,
            max_holes,
            preserve,
            min_rows,
            max_final_height,
            ms / 1000,
            cap,
            ct.byref(nodes),
            *(a.ctypes.data for a in arrays),
        )
        result = dict(
            status=status, nodes=nodes.value, ms=(perf_counter() - start) * 1000
        )
        if status == 0:
            result["route"] = [a[: len(pieces)].tolist() for a in arrays]
        return result


def replay_witness(result, game, i, rules, environment, prefix=()):
    if result["status"] != 0:
        return
    boards, effects, keys, holds = result["route"]
    real = real_replay(game, i, [*prefix, *keys], rules, environment)
    assert [(r["board"], r["effect"], r["hold"]) for r in real[len(prefix) :]] == list(
        zip(boards, effects, holds, strict=True)
    )
    result["max_height"] = max(r["height"] for r in real)
    result["max_holes"] = max(r["holes"] for r in real)
    result["breaks"] = sum(r["break_bank"] for r in real)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", default="puct_15")
    parser.add_argument("--min-height", type=int, default=19)
    parser.add_argument("--ms", type=float, default=150)
    parser.add_argument("--nodes", type=int, default=500_000)
    args = parser.parse_args()
    trace = args.trace.read_bytes()
    games = [g for g in json.loads(trace)[args.arm] if g["own_death"]]
    engine, guard = PathQuery(args.library), Native(args.library)
    rules, environment = shapes_and_kicks(), core()
    receipts = []
    for game in games:
        real_replay(game, game["locks"], [], rules, environment, legal=False)
        events = game["trajectory"]
        for i, event in enumerate(events[1:], 1):
            state = root(game, i)
            board, shown, hold, bank, _ = state
            if not hold or bank < 4 or height(board) < args.min_height:
                continue
            effect = event["effect"]
            after = (event["board"], shown[1:], event["pieces_after"][1], *effect[:2])
            selected = dict(
                seed=game["seed"],
                lock=i + 1,
                height=height(board),
                holes=holes(board),
                bank=bank,
                shown=shown,
                hold=hold,
                keys=event["keys"],
                depth_results=[],
            )
            pref = (event["keys"],)
            for depth in range(6, 1, -1):
                factual = (
                    {"status": 1, "nodes": 0, "ms": 0.0}
                    if effect[-1]
                    else engine.run(
                        after[0],
                        after[1][: depth - 1],
                        *after[2:],
                        400,
                        0,
                        args.ms,
                        args.nodes,
                    )
                )
                row = dict(depth=depth, factual_unrestricted=factual)
                if factual["status"] == 1:
                    shorter_state = state[0], shown[:depth], *state[2:]
                    for preserve, label, limit in (
                        (2, "preserve_all", 50),
                        (1, "preserve_first", 50),
                        (0, "unrestricted", 400),
                    ):
                        alternative = engine.run(
                            *shorter_state, limit, preserve, args.ms, args.nodes
                        )
                        replay_witness(alternative, game, i, rules, environment)
                        row[label] = alternative
                        if alternative["status"] == 0:
                            break
                    if depth == 6:
                        row["original_guard"] = guard.run(
                            *state, ms=args.ms, cap=args.nodes, max_holes=50
                        )
                elif factual["status"] == 0:
                    # A six-lock route with the same first action establishes
                    # all its shorter prefixes with the same hole constraint.
                    positive = engine.run(
                        after[0],
                        after[1][: depth - 1],
                        *after[2:],
                        50,
                        0,
                        args.ms,
                        args.nodes,
                    )
                    replay_witness(positive, game, i, rules, environment, pref)
                    row["factual_real_holes"] = positive
                selected["depth_results"].append(row)
                if factual["status"] == 0 or any(
                    row.get(label, {}).get("status") == 0
                    for label in ("preserve_all", "preserve_first", "unrestricted")
                ):
                    break
            receipts.append(selected)
    with args.out.open("x") as handle:
        json.dump(
            dict(
                trace_sha256=sha256(trace).hexdigest(),
                library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                arm=args.arm,
                min_height=args.min_height,
                ms=args.ms,
                max_nodes=args.nodes,
                roots=receipts,
            ),
            handle,
            separators=(",", ":"),
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
