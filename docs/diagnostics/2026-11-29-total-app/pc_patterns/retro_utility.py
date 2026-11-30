"""Compare a public stopping-value PC10 policy with lexicographic completion policies."""

import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from retro_book import revealed
from retro_close import load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook, check_public_queue
from retro_variable_recovery import unique_stops
from retro_warm import PackedBook, load_library


SCALE = 1000


def scaled(number):
    result = round(number * SCALE)
    if not 0 <= result <= 100 * SCALE or abs(result / SCALE - number) > 1e-10:
        raise ValueError("Use a nonnegative value through 100 with three decimals")
    return result


def load_utility(path):
    library = ctypes.CDLL(str(path.resolve()))

    def array(dtype, dimensions):
        return np.ctypeslib.ndpointer(
            dtype=dtype, ndim=dimensions, flags="C_CONTIGUOUS"
        )

    library.pc_utility_create.argtypes = [
        array(np.uint8, 1),
        ctypes.c_int,
        array(np.int32, 1),
        array(np.int32, 2),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.pc_utility_create.restype = ctypes.c_void_p
    library.pc_utility_destroy.argtypes = [ctypes.c_void_p]
    library.pc_utility_destroy.restype = None
    library.pc_utility_query.argtypes = [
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
    library.pc_utility_query.restype = ctypes.c_int
    return library


class NativeUtility:
    """Choose a graph action or hand off with zero further modeled excess."""

    def __init__(self, library, packed, rate, bonus, cache_bits=19):
        self.library, self.packed, self.book = library, packed, packed.book
        self.rate, self.bonus = scaled(rate), scaled(bonus)
        self.handle = library.pc_utility_create(
            *packed.arrays[:4], self.rate, self.bonus, cache_bits
        )
        if not self.handle:
            raise RuntimeError("Unable to create native utility solver")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.handle:
            self.library.pc_utility_destroy(self.handle)
            self.handle = None

    def decide(self, states, preview, remainder, hold, bank, combo, *, deadline, nodes):
        began = perf_counter()
        check_public_queue(preview, remainder, hold)
        queue = sum(kind << (3 * i) for i, kind in enumerate(preview))
        out = np.zeros(12, np.int64)
        status = self.library.pc_utility_query(
            self.handle,
            states[0],
            queue,
            remainder,
            hold,
            bank,
            combo,
            max(0, int((deadline - perf_counter()) * 1e9)),
            nodes,
            out,
        )
        elapsed = (perf_counter() - began) * 1000
        if status < 0:
            raise ValueError("Public utility query is outside native range")
        (
            edge,
            mass,
            complete,
            credit,
            generated,
            payable,
            locks,
            value,
            work,
            hits,
            actions,
            visits,
        ) = map(int, out)
        stopped = (
            "deadline"
            if status == 1 or perf_counter() >= deadline
            else "nodes"
            if status == 2
            else None
        )
        report = dict(
            milliseconds=elapsed,
            stopped=stopped,
            computed=work,
            cache_hits=hits,
            actions=actions,
            visited=visits,
        )
        if stopped:
            return None, report
        assert 0 <= complete <= mass and mass > 0
        assert (
            value
            == SCALE * (generated + payable) - self.rate * locks + self.bonus * complete
        )
        assert value >= 0
        action = self.packed.action(edge, preview[0], hold)
        report.update(
            keys=action.keys if action else None,
            total_future_suffixes=mass,
            completed_suffixes=complete,
            successful_credit=credit,
            attempted_credit=generated + payable,
            attempted_locks=locks,
            generated_mass=generated,
            net_payable_mass=payable,
            utility_mass_scaled=value,
            expected_utility=value / (mass * SCALE),
            completion_probability=complete / mass,
            expected_attempt_locks=locks / mass,
            expected_credit=(generated + payable) / mass,
        )
        return action, report


def comparisons(group, rate, bonuses):
    results = {}
    for bonus in bonuses:
        tag = f"bonus_{bonus:g}"
        paired = [
            row
            for row in group
            if not any(row[name]["stopped"] for name in (tag, "completion", "target12"))
        ]
        counts = Counter()
        utility, completion, exposure, earned, timings = [], [], [], [], []
        for row in paired:
            new = row[tag]
            mass = new["total_future_suffixes"]
            present = new["keys"] is not None
            counts["selected"] += present
            counts["picked_prefix_without_completion"] += (
                present and new["completed_suffixes"] == 0
            )
            for name in ("completion", "target12"):
                old = row[name]
                assert mass == old["total_future_suffixes"]
                alternative = (
                    SCALE * old["attempted_credit"]
                    - scaled(rate) * old["attempted_locks"]
                    + scaled(bonus) * old["completed_suffixes"]
                )
                # A fresh handoff is admissible even when the fixed reference attempted a prefix.
                assert new["utility_mass_scaled"] >= max(0, alternative)
                counts[f"changed_{name}"] += new["keys"] != old["keys"]
                counts[f"strict_{name}"] += new["utility_mass_scaled"] > alternative
                counts[f"strict_{name}_with_root_handoff"] += new[
                    "utility_mass_scaled"
                ] > max(0, alternative)
                row[name][f"expected_utility_{tag}"] = alternative / (mass * SCALE)
            utility.append(new["expected_utility"])
            completion.append(new["completion_probability"])
            exposure.append(new["expected_attempt_locks"])
            earned.append(new["expected_credit"])
            timings.append(new["milliseconds"])
        results[tag] = dict(
            resolved=len(paired),
            total=len(group),
            counts=counts,
            mean_expected_utility=mean(utility) if utility else None,
            mean_completion=mean(completion) if completion else None,
            mean_attempted_locks=mean(exposure) if exposure else None,
            mean_credit=mean(earned) if earned else None,
            median_ms=median(timings) if timings else None,
            references={
                name: dict(
                    mean_expected_utility=mean(
                        r[name][f"expected_utility_{tag}"] for r in paired
                    ),
                    mean_clipped_utility=mean(
                        max(0, r[name][f"expected_utility_{tag}"]) for r in paired
                    ),
                    mean_completion=mean(
                        r[name]["completion_probability"] for r in paired
                    ),
                    mean_attempted_locks=mean(
                        r[name]["expected_attempt_locks"] for r in paired
                    ),
                    mean_credit=mean(
                        r[name]["attempted_credit"] / r[name]["total_future_suffixes"]
                        for r in paired
                    ),
                )
                for name in ("completion", "target12")
            }
            if paired
            else {},
        )
    return results


def observations(book, warm_file, cold_file, closed_files):
    warm = json.loads(warm_file.read_text())
    cold = json.loads(cold_file.read_text())
    result = []
    for report in warm["rows"]:
        row = report["observation"]
        result.append(dict(row, node=book.roots[0], group="warm"))
    for seed, row in cold["roots"].items():
        preview = tuple(row["visible"])
        result.append(
            dict(
                seed=int(seed),
                node=book.roots[0],
                group="cold",
                preview=preview,
                hold=0,
                bank=-1,
                combo=-1,
                remainder=revealed(0, preview),
            )
        )
    closed, _ = unique_stops([json.loads(file.read_text()) for file in closed_files])
    for row in closed:
        stop = row["stop"]
        result.append(
            dict(
                stop,
                group="closed_stop",
                seed=row["seed"],
                preview=stop["visible"],
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "overlay", "v1", "utility", "warm", "cold", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("closed", type=Path, nargs="+")
    parser.add_argument("--rate", type=float, default=1)
    parser.add_argument("--bonuses", type=float, nargs="+", default=(0, 2, 4))
    parser.add_argument("--ms", type=float, default=2500)
    parser.add_argument("--nodes", type=int, default=3_000_000)
    parser.add_argument("--cache-bits", type=int, default=19)
    parser.add_argument("--per-group", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    data = args.book.read_bytes()
    digest = sha256(data).hexdigest()
    book = MergedBook(json.loads(data))
    load_overlay(book, args.overlay, digest)
    packed = PackedBook(book)
    baseline, utility = load_library(args.v1), load_utility(args.utility)
    rows, scopes = [], Counter()
    with ExitStack() as stack:
        reference = stack.enter_context(NativePublic(baseline, packed, args.cache_bits))
        alternatives = {
            bonus: stack.enter_context(
                NativeUtility(utility, packed, args.rate, bonus, args.cache_bits)
            )
            for bonus in args.bonuses
        }
        for point in observations(book, args.warm, args.cold, args.closed):
            group = point["group"]
            scopes[group] += 1
            if args.per_group is not None and scopes[group] > args.per_group:
                continue
            public = (
                (point["node"],),
                tuple(point["preview"]),
                point["remainder"],
                point["hold"],
                point["bank"],
                point["combo"],
            )
            row = dict(observation=point)
            for tag, target in (("completion", 0), ("target12", 12)):
                _, row[tag] = reference.decide(
                    *public,
                    target,
                    deadline=perf_counter() + args.ms / 1000,
                    nodes=args.nodes,
                    fallback_rate=args.rate,
                )
            for bonus, solver in alternatives.items():
                _, row[f"bonus_{bonus:g}"] = solver.decide(
                    *public, deadline=perf_counter() + args.ms / 1000, nodes=args.nodes
                )
            rows.append(row)
    summary = {
        group: comparisons(
            [r for r in rows if r["observation"]["group"] == group],
            args.rate,
            args.bonuses,
        )
        for group in scopes
    }
    sources = (args.overlay, args.v1, args.utility, args.warm, args.cold, *args.closed)
    report = dict(
        book_sha256=digest,
        rate=args.rate,
        bonuses=args.bonuses,
        query_ms=args.ms,
        nodes=args.nodes,
        cache_bits=args.cache_bits,
        available=scopes,
        sources={path.name: sha256(path.read_bytes()).hexdigest() for path in sources},
        summary=summary,
        rows=rows,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
