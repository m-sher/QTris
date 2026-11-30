"""Search public six-lock perfect-clear repairs with an admissible column bound."""

import argparse
import ctypes
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from operator import index
from pathlib import Path
from time import perf_counter
import sys

import numpy as np


MAX_LOCKS = 7
COLS = 1 << np.arange(10, dtype=np.uint16)


def payable(bank):
    return bank if bank >= 4 else 0


@dataclass(frozen=True)
class RepairStep:
    keys: tuple[int, ...]
    board: tuple[int, ...]
    hold: int
    bank: int
    combo: int
    lines: int
    attack: int


@dataclass(frozen=True)
class RepairPlan:
    steps: tuple[RepairStep, ...]
    credit: int
    generated: int
    payable_delta: int


@dataclass(frozen=True)
class TerminalHold:
    held: int
    keys_with_hold: tuple[int, ...]
    board: tuple[int, ...]
    bank: int
    combo: int
    lines: int
    attack: int

    def resolve(self, active, held):
        """Bind the last key buffer and outgoing hold to the real observation."""
        active, held = index(active), index(held)
        if not 1 <= active <= 7 or held != self.held:
            raise ValueError(
                "Wildcard repair final observation disagrees with held piece"
            )
        keys = self.keys_with_hold[1:] if active == held else self.keys_with_hold
        return RepairStep(
            keys, self.board, active, self.bank, self.combo, self.lines, self.attack
        )


@dataclass(frozen=True)
class UniversalRepairPlan:
    prefix: tuple[RepairStep, ...]
    final: TerminalHold
    credit: int
    generated: int
    payable_delta: int


@dataclass(frozen=True)
class RepairResult:
    plan: RepairPlan | UniversalRepairPlan | None
    status: str
    milliseconds: float
    nodes: int
    projection_tests: int
    projection_rejects: int
    projection_hits: int
    best_credit: int | None


class ColumnPC:
    """Return executable public repairs that reach empty with an unbroken bank."""

    max_locks = MAX_LOCKS

    def __init__(self, library_path, max_holes=50):
        self.max_holes = -1 if max_holes is None else index(max_holes)
        if max_holes is not None and not 0 <= self.max_holes < 2**31:
            raise ValueError("Invalid max_holes")
        library = ctypes.CDLL(str(Path(library_path).resolve()))
        self._solve = library.column_pc_solve_c

        def pointer(dtype, dimensions):
            return np.ctypeslib.ndpointer(
                dtype=dtype, ndim=dimensions, flags="C_CONTIGUOUS"
            )

        self._solve.argtypes = [
            pointer(np.uint16, 1),
            pointer(np.int32, 1),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_bool,
            pointer(np.int64, 1),
            pointer(np.int8, 2),
            pointer(np.int8, 2),
            pointer(np.int32, 2),
            pointer(np.uint16, 2),
            pointer(np.int8, 1),
        ]
        self._solve.restype = ctypes.c_int
        self._solve_wild = getattr(library, "column_pc_wild_solve_c", None)
        if self._solve_wild is not None:
            self._solve_wild.argtypes = self._solve.argtypes
            self._solve_wild.restype = ctypes.c_int

    def solve(
        self,
        board,
        visible,
        hold,
        bank,
        combo,
        *,
        locks,
        deadline,
        min_credit=0,
        max_nodes=1_000_000,
        column_filter=True,
    ):
        """Solve within the given absolute deadline and release only a certified plan."""
        return self._query(
            board,
            visible,
            hold,
            bank,
            combo,
            locks=locks,
            deadline=deadline,
            min_credit=min_credit,
            max_nodes=max_nodes,
            column_filter=column_filter,
            wildcard=False,
        )

    def solve_wild_final(
        self,
        board,
        visible,
        hold,
        bank,
        combo,
        *,
        deadline,
        min_credit=0,
        max_nodes=1_000_000,
        column_filter=True,
    ):
        """Certify seven locks ending by playing the known reserve on a wildcard active."""
        if self._solve_wild is None:
            raise RuntimeError(
                "Wildcard repair requires the column_pc_wild_solve_c symbol"
            )
        return self._query(
            board,
            visible,
            hold,
            bank,
            combo,
            locks=7,
            deadline=deadline,
            min_credit=min_credit,
            max_nodes=max_nodes,
            column_filter=column_filter,
            wildcard=True,
        )

    def _query(
        self,
        board,
        visible,
        hold,
        bank,
        combo,
        *,
        locks,
        deadline,
        min_credit,
        max_nodes,
        column_filter,
        wildcard,
    ):
        started = perf_counter()
        locks, hold, bank, combo, max_nodes = map(
            index, (locks, hold, bank, combo, max_nodes)
        )
        if (
            not 1 <= locks <= self.max_locks
            or not 0 <= hold <= 7
            or not -1 <= bank <= 2**31 - 1 - self.max_locks
            or not -1 <= combo <= 2**31 - 1 - self.max_locks
            or not 1 <= max_nodes < 2**63
            or not isfinite(deadline)
        ):
            raise ValueError("Invalid bounded PC repair arguments")
        known = tuple(map(index, visible))
        known_count = (
            len(known) == 6 and hold
            if wildcard
            else locks <= len(known) <= self.max_locks
        )
        if not known_count or any(not 1 <= piece <= 7 for piece in known):
            raise ValueError(
                "Expected enough explicitly public pieces for the lock horizon"
            )
        raw = np.asarray(known[: locks + int(not hold)], dtype=np.int32)
        threshold = -1 if min_credit is None else index(min_credit) + payable(bank)
        if min_credit is not None and not payable(bank) <= threshold < 2**63:
            raise ValueError("Expected a nonnegative minimum credit or None")
        masks = np.asarray(board)
        if masks.shape == (40, 10):
            masks = (masks != 0) @ COLS
        if (
            masks.shape != (40,)
            or not np.issubdtype(masks.dtype, np.integer)
            or np.any((masks < 0) | (masks > 1023))
        ):
            raise ValueError("Expected valid [40] row masks or [40, 10] occupancy")
        masks = np.ascontiguousarray(masks, dtype=np.uint16)
        moves = np.empty((locks, 5), dtype=np.int8)
        keys = np.empty((locks, 15), dtype=np.int8)
        effects = np.empty((locks, 5), dtype=np.int32)
        boards = np.empty((locks, 40), dtype=np.uint16)
        holds = np.empty(locks, dtype=np.int8)
        stats = np.zeros(7, dtype=np.int64)
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return RepairResult(
                None, "deadline", (perf_counter() - started) * 1000, 0, 0, 0, 0, None
            )
        solve = self._solve_wild if wildcard else self._solve
        found = solve(
            masks,
            raw,
            len(raw),
            hold,
            bank,
            combo,
            locks,
            self.max_holes,
            max_nodes,
            remaining,
            threshold,
            column_filter,
            stats,
            moves,
            keys,
            effects,
            boards,
            holds,
        )
        if found not in (0, locks):
            raise RuntimeError("Native repair returned an invalid path length")
        nodes, limit, tests, rejected, hits, value, accepted = map(int, stats)
        plan = None
        credit = value - payable(bank) if found else None
        reason = None
        if found and not limit and (threshold < 0 or value >= threshold):
            steps = []
            for row in range(found):
                after_bank, after_combo, lines, attack, died = map(int, effects[row])
                path = tuple(int(key) for key in keys[row] if key != 11)
                if died or after_bank < bank or not path or path[-1] != 10:
                    raise RuntimeError(
                        "Computed repair failed its scoring and key gate"
                    )
                steps.append(
                    RepairStep(
                        path,
                        tuple(map(int, boards[row])),
                        int(holds[row]),
                        after_bank,
                        after_combo,
                        lines,
                        attack,
                    )
                )
            generated = sum(step.attack for step in steps)
            bank_delta = payable(steps[-1].bank) - payable(bank)
            if any(steps[-1].board) or credit != generated + bank_delta:
                raise RuntimeError(
                    "Computed repair differs from its empty-board ledger"
                )
            if wildcard:
                last = steps[-1]
                if last.keys[0] != 1 or last.hold != 0 or not steps[-2].hold:
                    raise RuntimeError(
                        "Wildcard repair did not spend known hold on the final lock"
                    )
                final = TerminalHold(
                    steps[-2].hold,
                    last.keys,
                    last.board,
                    last.bank,
                    last.combo,
                    last.lines,
                    last.attack,
                )
                plan = UniversalRepairPlan(
                    tuple(steps[:-1]), final, credit, generated, bank_delta
                )
            else:
                plan = RepairPlan(tuple(steps), credit, generated, bank_delta)
            reason = "certified" if accepted else "optimal"
        ended = perf_counter()
        if limit == 2 or ended >= deadline:
            reason, plan = "deadline", None
        elif limit == 1:
            reason, plan = "nodes", None
        elif reason is None:
            reason = "below_threshold" if found else "no_completion"
        return RepairResult(
            plan, reason, (ended - started) * 1000, nodes, tests, rejected, hits, credit
        )


def main():
    from known_book_keycheck import core
    from retro_known_tail_repair import Lock, public_supply, verify_plan
    from retro_variable_recovery import unique_stops

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--ms", type=float, default=60)
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--count", type=int)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not isfinite(args.ms) or args.ms <= 0 or args.nodes < 1:
        parser.error("Expected a fresh report path and positive budgets")
    cases, _ = unique_stops([json.loads(path.read_bytes()) for path in args.runs])
    cases = [case for case in cases if public_supply(case["stop"])][: args.count]
    engine, environment = ColumnPC(args.library), core()
    rows = []
    for case in cases:
        stop, entry = case["stop"], case["cycle_entry"]
        shown = public_supply(stop)
        board = (0,) * (40 - len(stop["board"])) + tuple(stop["board"])
        spent = (
            case["generated"]
            - entry["generated"]
            + payable(stop["bank"])
            - payable(entry["bank"])
        )
        row = dict(
            seed=case["seed"], lock=stop["lock"], depth=stop["depth"], queries={}
        )
        for label, minimum, filtered in (
            ("column_any", 0, True),
            ("column_target12", max(0, 12 - spent), True),
            ("baseline_any", 0, False),
        ):
            if not filtered and not args.baseline:
                continue
            result = engine.solve(
                board,
                shown,
                stop["hold"],
                stop["bank"],
                stop["combo"],
                locks=len(shown),
                deadline=perf_counter() + args.ms / 1000,
                max_nodes=args.nodes,
                min_credit=minimum,
                column_filter=filtered,
            )
            event = asdict(result)
            if result.plan:
                actions = [
                    Lock(
                        step.keys,
                        (step.bank, step.combo, step.lines, step.attack, 0),
                        step.board,
                    )
                    for step in result.plan.steps
                ]
                event["verified"] = verify_plan(environment, case, shown, actions)
                if event["verified"]["credit"] != spent + result.plan.credit:
                    raise RuntimeError(
                        "Verified full-cycle credit differs from repair ledger"
                    )
            row["queries"][label] = event
        rows.append(row)
        print(
            row["seed"],
            row["lock"],
            row["depth"],
            {
                key: (
                    value["status"],
                    round(value["milliseconds"], 2),
                    value.get("verified", {}).get("credit"),
                )
                for key, value in row["queries"].items()
            },
            flush=True,
        )
    summaries = {}
    for depth in (3, 4):
        labels = Counter()
        for row in rows:
            if row["depth"] != depth:
                continue
            for name, query in row["queries"].items():
                labels[name, query["status"]] += 1
        summaries[depth] = {
            f"{name}/{status}": n for (name, status), n in labels.items()
        }
    if "tensorflow" in sys.modules:
        raise RuntimeError("Repair evaluation unexpectedly imported TensorFlow")
    with args.output.open("x") as output:
        json.dump(
            dict(
                scope=__doc__,
                milliseconds=args.ms,
                max_nodes=args.nodes,
                hashes={
                    str(path): sha256(path.read_bytes()).hexdigest()
                    for path in [args.library, *args.runs]
                },
                results=rows,
                summaries=summaries,
            ),
            output,
            indent=2,
        )
        output.write("\n")
    print(summaries, flush=True)


if __name__ == "__main__":
    main()
