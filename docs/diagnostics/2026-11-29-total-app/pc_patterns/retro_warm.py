"""Evaluate a compiled, public warm perfect-clear controller on natural exits."""

import argparse
from collections import Counter
import ctypes
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from retro_bellman import Bellman, inventory_profiles
from retro_book import LOCKS, Action, revealed
from retro_merge import MergedBook, check_public_queue
from retro_sold import exact_book_lock


def load_library(path):
    library = ctypes.CDLL(str(path.resolve()))

    def array(dtype, n):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=n, flags="C_CONTIGUOUS")

    library.warm_bellman_create.argtypes = [
        array(np.uint8, 1),
        ctypes.c_int,
        array(np.int32, 1),
        array(np.int32, 2),
        array(np.int32, 1),
        array(np.uint64, 1),
        ctypes.c_int,
    ]
    library.warm_bellman_create.restype = ctypes.c_void_p
    library.warm_bellman_solve.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int,
        array(np.int64, 1),
    ]
    library.warm_bellman_solve.restype = ctypes.c_int
    library.warm_bellman_destroy.argtypes = [ctypes.c_void_p]
    library.warm_bellman_destroy.restype = None
    return library


class PackedBook:
    def __init__(self, book):
        self.book = book
        paths = sorted(
            {keys for group in book.edges.values() for _, keys in group},
            key=lambda path: (len(path), path),
        )
        ranks = {keys: i for i, keys in enumerate(paths)}
        depths = np.array([node[0] for node in book.nodes], dtype=np.uint8)
        offsets, rows, self.actions = [0], [], []
        for node in range(len(book.nodes)):
            for piece in range(1, 8):
                for swap in (False, True):
                    for (dest, lines, base), keys in book.edges.get(
                        (node, piece, swap), ()
                    ):
                        rank = ranks[keys]
                        rows.append((dest, lines, base, rank))
                        self.actions.append((dest, lines, base, swap, keys))
                    offsets.append(len(rows))
        ranges, profiles = [0], []
        for values in inventory_profiles(book):
            profiles.extend(sorted(values))
            ranges.append(len(profiles))
        self.arrays = (
            depths,
            len(depths),
            np.asarray(offsets, dtype=np.int32),
            np.asarray(rows, dtype=np.int32).reshape(-1, 4),
            np.asarray(ranges, dtype=np.int32),
            np.asarray(profiles, dtype=np.uint64),
        )

    def action(self, edge, active, hold):
        if edge < 0:
            return None
        dest, lines, base, swap, keys = self.actions[edge]
        return Action(
            (dest,),
            self.book.nodes[dest][1],
            keys,
            active if swap else hold,
            1 + int(swap and not hold),
            lines,
            base,
        )


class NativeWarm:
    """Choose a single causal occupied-hold action within a shared decision budget."""

    def __init__(self, library, packed, cache_bits=19):
        self.library = library
        self.packed = packed
        self.book = packed.book
        self.handle = library.warm_bellman_create(*packed.arrays, cache_bits)
        if not self.handle:
            raise RuntimeError("Unable to allocate the fixed native Bellman cache")

    def close(self):
        if self.handle:
            self.library.warm_bellman_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def decide(
        self,
        states,
        preview,
        remainder,
        hold,
        combo,
        target,
        *,
        nodes,
        deadline,
        fallback_rate,
    ):
        if not hold:
            raise ValueError("The compiled warm solver requires occupied hold")
        return self._query(
            self.library.warm_bellman_solve,
            states,
            preview,
            remainder,
            hold,
            (combo, max(0, target)),
            nodes=nodes,
            deadline=deadline,
            fallback_rate=fallback_rate,
        )

    def _query(
        self,
        solve,
        states,
        preview,
        remainder,
        hold,
        counters,
        *,
        nodes,
        deadline,
        fallback_rate,
    ):
        began = perf_counter()
        if began >= deadline:
            return None, dict(stopped="deadline", milliseconds=0.0)
        if not self.handle:
            raise RuntimeError("Native planner is closed")
        check_public_queue(preview, remainder, hold)
        (node,) = states
        queue = sum(int(kind) << (3 * i) for i, kind in enumerate(preview))
        output = np.zeros(12, dtype=np.int64)
        timeout = max(0, int((deadline - perf_counter()) * 1e9))
        status = solve(
            self.handle,
            node,
            queue,
            remainder,
            hold,
            *counters,
            timeout,
            nodes,
            output,
        )
        end = perf_counter()
        if status < 0:
            raise ValueError("Native warm Bellman input is outside the public range")
        (
            edge,
            mass,
            profits,
            finished,
            credit,
            attempted_credit,
            attempted_locks,
            *work,
        ) = map(int, output)
        stopped = (
            "deadline"
            if status == 1 or end >= deadline
            else ("nodes" if status == 2 else None)
        )
        report = dict(
            milliseconds=(end - began) * 1000,
            stopped=stopped,
            computed=work[0],
            cache_hits=work[1],
            inventory_rejects=work[2],
            actions=work[3],
            visited=work[4],
        )
        if stopped is not None:
            return None, report
        if not 0 <= profits <= finished <= mass or not mass:
            raise RuntimeError("Native warm Bellman returned invalid probability mass")
        action = self.packed.action(edge, preview[0], hold)
        report.update(
            total_future_suffixes=mass,
            target_suffixes=profits,
            completed_suffixes=finished,
            attempted_credit=attempted_credit,
            attempted_locks=attempted_locks,
            target_probability=profits / mass,
            failure_probability=1 - finished / mass,
            conditional_credit=credit / finished if finished else None,
            successful_credit=credit,
            expected_attempt_locks=attempted_locks / mass,
            expected_prefix_advantage=(
                attempted_credit - fallback_rate * attempted_locks
            )
            / mass,
            keys=action.keys if action else None,
        )
        return action, report


@dataclass
class Attempt:
    state: tuple
    bank: int
    expected_board: np.ndarray
    expected_bank: int
    expected_combo: int
    expected_hold: int
    expected_visible_prefix: tuple
    attack: int = 0
    locks: int = 0


@dataclass(frozen=True)
class WarmLimits:
    target: int
    nodes: int
    budget_ms: float
    min_profit: float
    min_advantage: float
    fallback_rate: float


class WarmCycle:
    """Admit one bounded warm proposal and return the supplied fallback otherwise."""

    def __init__(self, planner, args):
        self.planner = planner
        self.args = args
        self.attempt = None
        self.last_lock = -1
        self.counts = Counter()
        self.forecasts = []

    def abandon(self, reason):
        self.counts[reason] += 1
        if self.attempt is not None:
            self.counts["abandoned"] += 1
        self.attempt = None

    def select(
        self,
        batch,
        board,
        pieces,
        bank,
        combo,
        remainder,
        baseline,
        lock,
        left,
        started,
    ):
        if lock <= self.last_lock:
            return None
        self.last_lock = lock
        active, hold, *preview = map(int, pieces)
        attempt = self.attempt
        if bank < 4 or not hold:
            if attempt is not None:
                self.abandon("unexpected_public_state")
            return None
        if attempt is None:
            if left < LOCKS or board.any():
                return None
            state = self.planner.book.roots
            target = self.args.target
        else:
            if (
                not np.array_equal(attempt.expected_board, board)
                or (bank, combo) != (attempt.expected_bank, attempt.expected_combo)
                or hold != attempt.expected_hold
                or (active, *preview[:4]) != attempt.expected_visible_prefix
            ):
                self.abandon("unexpected_public_state")
                return None
            state = attempt.state
            target = self.args.target - attempt.attack - (bank - attempt.bank)
        deadline = min(started + 0.096, perf_counter() + self.args.budget_ms / 1000)
        action, forecast = self.planner.decide(
            state,
            (active, *preview),
            remainder,
            hold,
            combo,
            target,
            nodes=self.args.nodes,
            deadline=deadline,
            fallback_rate=self.args.fallback_rate,
        )
        self.counts["queries"] += 1
        if attempt is None:
            self.forecasts.append(dict(lock=lock + 1, **forecast))
        if action is None:
            self.abandon(forecast["stopped"] or "no_route")
            return None
        if attempt is None and (
            forecast["target_probability"] < self.args.min_profit
            or forecast["expected_prefix_advantage"] < self.args.min_advantage
        ):
            self.counts["below_admission"] += 1
            return None
        exact = exact_book_lock(batch, action, bank, combo)
        if exact is None or perf_counter() >= deadline:
            self.abandon("deadline" if exact is not None else "no_exact_lock")
            return None
        index, after, after_bank, after_combo, attack = exact
        if attempt is None:
            attempt = Attempt(state, bank, board, bank, combo, hold, ())
            self.counts["started"] += 1
        attempt.state = action.states
        attempt.expected_board = after
        attempt.expected_bank, attempt.expected_combo = after_bank, after_combo
        attempt.expected_hold = action.held
        attempt.expected_visible_prefix = tuple(preview)
        attempt.attack += attack
        attempt.locks += 1
        self.counts["executed"] += 1
        self.counts["changed_choices"] += index != baseline
        if self.planner.book.done(action.states):
            if after.any() or attempt.locks != LOCKS:
                raise RuntimeError(
                    "Warm book did not finish at its verified empty endpoint"
                )
            self.counts["completed"] += 1
            self.counts["completed_at_target"] += (
                attempt.attack + after_bank - attempt.bank >= self.args.target
            )
            self.attempt = None
        else:
            self.attempt = attempt
        return index

    def report(self):
        return dict(
            counts=dict(self.counts),
            forecasts=self.forecasts,
            pending=self.attempt is not None,
        )


def natural_exits(path):
    encoded = path.read_bytes()
    identity = sha256(encoded).hexdigest()
    report = json.loads(encoded)
    arms = report.get("arms", {"sold_pc18": report})
    for arm, data in arms.items():
        for game in data["games"]:
            trace = game["trajectory"]
            initial = trace[0]["pieces_before"]
            mask = revealed(0, [initial[0], *initial[2:]])
            for i, step in enumerate(trace):
                active, hold, *preview = map(int, step["pieces_before"])
                after = tuple(map(int, step["pieces_after"]))
                consumed = 1 + int(bool(step["move"][0]) and hold == 0)
                if i:
                    if trace[i - 1]["pieces_after"] != step["pieces_before"]:
                        raise ValueError(
                            "Saved trace has a public observation discontinuity"
                        )
                prior = (active, *preview)
                following = (after[0], *after[2:])
                if (
                    consumed != step["draw_advance"]
                    or bool(step["move"][0]) != (step["keys"][0] == 1)
                    or following[:-consumed] != prior[consumed:]
                    or after[1] != (active if step["move"][0] else hold)
                ):
                    raise ValueError(
                        "Saved draw advance or hold disagrees with the key path"
                    )
                mask = revealed(mask, following[-consumed:])
                bank, combo, lines, _, died = step["effect"]
                if not lines or bank < 4 or died or any(step["board"]) or not after[1]:
                    continue
                following_locks = trace[i + 1 : i + 1 + LOCKS]
                if len(following_locks) != LOCKS or any(
                    event["effect"][4] for event in following_locks
                ):
                    continue
                check_public_queue(following, mask, after[1])
                later_bank = following_locks[-1]["effect"][0]
                baseline = (
                    sum(event["effect"][3] for event in following_locks)
                    + max(later_bank, 0) * (later_bank >= 4)
                    - bank
                )
                ms = following_locks[0].get("decision_ms")
                yield dict(
                    trace=path.name,
                    trace_sha256=identity,
                    arm=arm,
                    seed=game["seed"],
                    exit_lock=i + 1,
                    preview=following,
                    hold=after[1],
                    bank=bank,
                    combo=combo,
                    remainder=mask,
                    baseline_next_ten_credit=baseline,
                    baseline_next_lock_ms=ms,
                )


def compare(args):
    encoded = args.book.read_bytes()
    book = MergedBook(json.loads(encoded))
    packed = PackedBook(book)
    library = load_library(args.library)
    reference = None if args.native_only else Bellman(book, 300_000, profit_first=True)
    exits = [exit for path in args.trace for exit in natural_exits(path)]
    group_counts = Counter()
    observations = []
    for exit in exits:
        group = exit["trace"], exit["arm"]
        if group_counts[group] < args.per_arm:
            observations.append(exit)
        group_counts[group] += 1
    rows = []
    with (
        NativeWarm(library, packed, args.cache_bits) as full,
        NativeWarm(library, packed, args.cache_bits) as bounded,
    ):
        for observation in observations:
            public = (
                book.roots,
                observation["preview"],
                observation["remainder"],
                observation["hold"],
            )
            arguments = observation["combo"], args.target
            native, details = full.decide(
                *public,
                *arguments,
                nodes=args.nodes,
                deadline=perf_counter() + args.full_seconds,
                fallback_rate=args.fallback_rate,
            )
            python, old = None, None
            if reference is not None:
                python, old = reference.decide(
                    *public,
                    observation["bank"],
                    *arguments,
                    nodes=args.nodes,
                    seconds=args.full_seconds,
                )
            comparable = (
                details["stopped"] is None
                and old is not None
                and old["stopped"] is None
            )
            if comparable and (
                native != python.action
                or any(
                    details[k] != old[k]
                    for k in (
                        "total_future_suffixes",
                        "target_suffixes",
                        "completed_suffixes",
                        "attempted_credit",
                        "attempted_locks",
                        "conditional_credit",
                    )
                )
            ):
                raise RuntimeError(
                    f"Compiled and Python probabilities disagree for {observation}"
                )
            fallback_ms = observation["baseline_next_lock_ms"]
            available = (
                min(args.budget_ms, 96 - fallback_ms)
                if fallback_ms is not None
                else args.budget_ms
            )
            _, short = bounded.decide(
                *public,
                *arguments,
                nodes=args.nodes,
                deadline=perf_counter() + available / 1000,
                fallback_rate=args.fallback_rate,
            )
            if (
                short["stopped"] is None
                and details["stopped"] is None
                and any(
                    short[k] != details[k]
                    for k in ("keys", "target_suffixes", "completed_suffixes")
                )
            ):
                raise RuntimeError(
                    "Budgeted result differs from the completed exact result"
                )
            rows.append(
                dict(
                    observation=observation,
                    comparable=comparable,
                    native=details,
                    python=old,
                    budget_ms=available,
                    bounded=short,
                )
            )
            print(
                observation["trace"],
                observation["exit_lock"],
                details.get("target_probability"),
                details["milliseconds"],
                old["milliseconds"] if old is not None else None,
                short["stopped"],
                flush=True,
            )
    if not rows:
        raise ValueError("No eligible natural warm exits")

    def times(key):
        return [row[key]["milliseconds"] for row in rows]

    return dict(
        scope="Development only. Exit observations came from saved live zero-garbage traces.",
        book_sha256=sha256(encoded).hexdigest(),
        graph=book.stats(),
        target=args.target,
        fallback_rate=args.fallback_rate,
        available_exits={"/".join(key): n for key, n in group_counts.items()},
        comparable=sum(row["comparable"] for row in rows),
        native_median_ms=median(times("native")),
        python_median_ms=median(times("python")) if reference is not None else None,
        full_resolved=sum(row["native"]["stopped"] is None for row in rows),
        bounded_resolved=sum(row["bounded"]["stopped"] is None for row in rows),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--per-arm", type=int, default=3)
    parser.add_argument("--target", type=int, default=12)
    parser.add_argument("--cache-bits", type=int, default=19)
    parser.add_argument("--nodes", type=int, default=800_000)
    parser.add_argument("--full-seconds", type=float, default=5)
    parser.add_argument("--budget-ms", type=float, default=30)
    parser.add_argument("--fallback-rate", type=float, default=1.0)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 1 <= args.target <= 63
        or not 4 <= args.cache_bits <= 23
        or min(args.per_arm, args.nodes, args.full_seconds, args.budget_ms) <= 0
        or not all(
            isfinite(x) for x in (args.full_seconds, args.budget_ms, args.fallback_rate)
        )
    ):
        parser.error("Expected finite positive settings and a fresh output")
    result = compare(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
