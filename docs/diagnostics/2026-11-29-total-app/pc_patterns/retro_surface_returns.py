"""Search public five-lock returns to a nonempty board or its reflection."""

import argparse
from collections import Counter, defaultdict
import ctypes
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from chain_audit import shapes_and_kicks
from mcts_pc_options import independent_step, ledger, public_roots, volume


LOCKS = 5
ROWS = 2
FALLBACK = "anytime_mcts"
REFLECT = tuple(int(f"{row:010b}"[::-1], 2) for row in range(1024))


class SurfaceReturns:
    def __init__(self, library_path, endpoint=False, above_cut=False):
        library = ctypes.CDLL(str(library_path.resolve()))

        def array(dtype, dim):
            return np.ctypeslib.ndpointer(dtype=dtype, ndim=dim, flags="C_CONTIGUOUS")

        if above_cut and endpoint:
            raise ValueError("The cut constraint is available for five-lock returns")
        self.above_cut = above_cut
        if above_cut:
            self.solve = library.surface_return_above_cut_c
        elif endpoint:
            self.solve = library.surface_endpoint_c
        else:
            self.solve = library.surface_return_five_c
        self.solve.argtypes = [
            array(np.uint16, 1),
            array(np.uint16, 1),
            array(np.int32, 1),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int64,
            array(np.int64, 1),
            array(np.int8, 2),
            array(np.int32, 2),
            array(np.uint16, 2),
            array(np.int8, 1),
        ]
        if endpoint:
            self.solve.argtypes += [ctypes.c_int] * 4
        elif above_cut:
            self.solve.argtypes.append(ctypes.c_int)
        self.solve.restype = ctypes.c_int

    def query(
        self,
        board,
        target,
        pieces,
        bank,
        combo,
        args,
        deadline=None,
        endpoint=(),
        cut=None,
    ):
        depth = endpoint[0] if endpoint else LOCKS
        if (cut is not None) != self.above_cut:
            raise ValueError("The query cut must agree with the native entry point")
        began = perf_counter()
        active, hold, *preview = pieces
        draws = (active, *preview[: depth - 1])
        start = np.asarray(board, dtype=np.uint16)
        finish = np.asarray(target, dtype=np.uint16)
        raw = np.asarray(draws, dtype=np.int32)
        stats = np.empty(5, np.int64)
        keys = np.empty((2 * depth, 15), np.int8)
        effects = np.empty((2 * depth, 5), np.int32)
        boards = np.empty((2 * depth, 40), np.uint16)
        holds = np.empty(2 * depth, np.int8)
        remaining = (deadline or began + args.ms / 1000) - perf_counter()
        if remaining <= 0:
            return "deadline", {}, {}, 1000 * (perf_counter() - began)
        status = self.solve(
            start,
            finish,
            raw,
            hold,
            bank,
            combo,
            remaining,
            args.nodes,
            stats,
            keys,
            effects,
            boards,
            holds,
            *(endpoint if cut is None else (cut,)),
        )
        elapsed = 1000 * (perf_counter() - began)
        if status not in (0, 1, 2):
            raise RuntimeError("Invalid nonempty surface query")
        plans = {}
        for i, label in enumerate(("any_hold", "same_hold")):
            if stats[3 + i] < 0:
                continue
            steps = []
            for step in range(i * depth, (i + 1) * depth):
                steps.append(
                    dict(
                        keys=[int(key) for key in keys[step] if key != 11],
                        effects=effects[step].tolist(),
                        board=boards[step].tolist(),
                        hold=int(holds[step]),
                    )
                )
            plans[label] = ledger(steps, bank) | dict(
                steps=steps, ending_hold=steps[-1]["hold"]
            )
            if plans[label]["credit"] != stats[3 + i]:
                raise RuntimeError("Native credit differs from replay ledger")
        work = dict(
            zip(
                ("nodes", "column_rejects", "row_rejects"),
                map(int, stats[:3]),
                strict=True,
            )
        )
        return ("exact", "nodes", "deadline")[status], plans, work, elapsed


def verify(board, target, pieces, bank, combo, plan, rules):
    active, hold, *preview = pieces
    for card, event in zip((active, *preview[: LOCKS - 1]), plan["steps"], strict=True):
        board, next_bank, combo, hold = independent_step(
            board, card, hold, bank, combo, event, rules
        )
        if not any(board) or next_bank < bank or event["hold"] != hold:
            raise ValueError(
                "Surface witness visits empty, loses the bank, or disagrees on hold"
            )
        bank = next_bank
    if board != target or plan["rows"] != ROWS:
        raise ValueError("Locked route does not return to the target surface")


def contrast(plan, actual):
    extra = plan["rows"] - actual["rows"]
    generated = plan["generated"] - actual["generated"]
    payable = plan["net_bank"] - actual["net_bank"]
    return dict(
        extra_rows=extra,
        added_generated=generated,
        added_payable=payable,
        added_credit=generated + payable,
        credit_gain_after_stock=generated + payable - 3 * extra,
        twice_generated_gain_after_stock=2 * generated - 5 * extra,
    )


def tally(stats, result, control):
    stats["witness"] += 1
    stats["at_least_6"] += result["credit"] >= 6
    stats["at_least_8"] += result["credit"] >= 8
    delta = contrast(result, control)
    stats["matched_rows_positive"] += (
        delta["extra_rows"] == 0 and delta["added_credit"] > 0
    )
    stats["matched_rows_both_positive"] += (
        delta["extra_rows"] == 0
        and delta["added_credit"] > 0
        and delta["added_generated"] > 0
    )
    stats["stock_adjusted_positive"] += delta["credit_gain_after_stock"] > 0
    stats["stock_adjusted_both_positive"] += (
        delta["credit_gain_after_stock"] > 0
        and delta["twice_generated_gain_after_stock"] > 0
    )
    return delta


@cache
def shelves(cells):
    if not 10 <= cells <= 36:
        return ()
    height, extra = divmod(cells, 9)
    result = set()
    for gap in range(10):
        columns = [col for col in range(10) if col != gap]
        for fill in (columns[:extra], columns[9 - extra :]):
            surface = tuple(
                0 if col == gap else height + (col in fill) for col in range(10)
            )
            rows = tuple(
                sum((n >= r) << col for col, n in enumerate(surface))
                for r in range(40, 0, -1)
            )
            result.add((rows, surface))
    return tuple(sorted(result))


def shelf_options(board):
    stock = volume(board)
    columns = [sum(bool(row & (1 << col)) for row in board) for col in range(10)]
    possible = [
        target
        for target, shape in shelves(stock)
        if all(n <= ROWS + after for n, after in zip(columns, shape, strict=True))
    ]
    return sorted(
        possible,
        key=lambda target: sum(
            (a ^ b).bit_count() for a, b in zip(board, target, strict=True)
        ),
    )


def survey(source, solver, args):
    rules = shapes_and_kicks()
    data = json.loads(source)["episodes"]
    counts = defaultdict(Counter)
    broad, cases = Counter(), []
    times = defaultdict(list)
    for game in data:
        trace = game["trajectory"]
        for offset, board, bank, combo, pieces, _ in public_roots(game, rules):
            actual = trace[offset : offset + LOCKS]
            if (
                len(actual) < LOCKS
                or bank < 4
                or not pieces[1]
                or not any(board)
                or any(step["decision_reason"] != FALLBACK for step in actual)
            ):
                continue
            broad["eligible"] += 1
            if args.limit is not None and broad["searched"] >= args.limit:
                continue
            broad["searched"] += 1
            control = ledger(actual, bank)
            broad["equal_rows_factual"] += control["rows"] == ROWS
            found = {}
            shared_deadline = None
            if args.family == "shelf":
                shelf = shelf_options(board)
                options = [("shelf", list(target)) for target in shelf]
                broad["roots_with_projectable_targets"] += bool(options)
                broad["roots_starting_in_family"] += tuple(board) in shelf
                shared_deadline = perf_counter() + args.ms / 1000
            else:
                reflection = [REFLECT[row] for row in board]
                options = [("identity", board)]
                if reflection != board:
                    options.append(("reflection", reflection))
            candidates = []
            measured = []
            for label, target in options:
                if shared_deadline is not None and perf_counter() >= shared_deadline:
                    break
                status, plans, work, spent = solver.query(
                    board, target, pieces, bank, combo, args, shared_deadline
                )
                measured.append((label, target, status, plans, work, spent))
            broad["roots_with_unqueried_targets"] += len(measured) < len(options)
            for label, target, status, plans, work, spent in measured:
                counts[label][status] += 1
                times[label].append(spent)
                row = dict(status=status, ms=spent, work=work, plans=plans)
                for key, plan in plans.items():
                    verify(board, target, pieces, bank, combo, plan, rules)
                    plan.update(tally(counts[f"{label}_{key}"], plan, control))
                if plans:
                    label_key = f"shelf_{len(found)}" if label == "shelf" else label
                    found[label_key] = row
                    candidates.append((label_key, plans["any_hold"]))
            if not candidates:
                continue
            winner, best = max(
                candidates, key=lambda pair: (pair[1]["credit"], pair[1]["generated"])
            )
            tally(broad, best, control)
            cases.append(
                dict(
                    seed=game["seed"],
                    lock=offset + 1,
                    board=board,
                    pieces=pieces,
                    bank=bank,
                    combo=combo,
                    winner=winner,
                    factual=control,
                    modes=found,
                )
            )
        print(game["seed"], dict(broad), flush=True)
    return dict(
        counts=broad,
        modes=counts,
        median_ms={m: median(v) for m, v in times.items()},
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ms", type=float, default=8.0)
    parser.add_argument("--nodes", type=int, default=750_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--family", choices=("identity", "shelf"), default="identity")
    args = parser.parse_args()
    if args.output.exists() or args.ms <= 0 or args.nodes < 1:
        parser.error("Expected a fresh report and positive query bounds")
    source = args.source.read_bytes()
    results = survey(source, SurfaceReturns(args.library), args)
    if "tensorflow" in sys.modules:
        raise RuntimeError("Unexpected TensorFlow import")
    with args.output.open("x") as output:
        json.dump(
            dict(
                source_sha256=sha256(source).hexdigest(),
                library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                budget_ms=args.ms,
                budget_scope="shared_root" if args.family == "shelf" else "per_target",
                family=args.family,
                nodes=args.nodes,
                **results,
            ),
            output,
            separators=(",", ":"),
        )
        output.write("\n")
    print(results["counts"], results["modes"], flush=True)


if __name__ == "__main__":
    main()
