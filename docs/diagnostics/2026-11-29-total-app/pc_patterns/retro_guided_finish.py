"""Compare static-guided and original exact short finishes on archived roots."""

import argparse
from collections import Counter, defaultdict
import ctypes
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles
import sys

import numpy as np

from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from mcts_pc_options import ledger, public_roots
from retro_short_finish_limits import (
    comparison,
    economics,
    nonoverlap,
    query,
    sizes,
    verify,
)
from retro_tile_order import placements


@cache
def tile_table():
    offsets, masks, kinds = [0], [], []
    for slot in placements(6):
        for mask, kind in slot:
            masks.append(mask)
            kinds.append(kind)
        offsets.append(len(masks))
    return (
        np.asarray(offsets, dtype=np.uint32),
        np.asarray(masks, dtype=np.uint64),
        np.asarray(kinds, dtype=np.uint32),
    )


class GuidedColumnPC(ColumnPC):
    def __init__(self, path, guide_gate=0):
        super().__init__(path)
        library = ctypes.CDLL(str(path.resolve()))
        set_table = library.column_pc_guide_tiles_c
        set_table.argtypes = [
            np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags="C_CONTIGUOUS")
            for dtype in (np.uint32, np.uint64, np.uint32)
        ]
        set_table.restype = None
        set_table(*tile_table())
        solve = library.column_pc_guided_solve_c
        solve.argtypes = [*self._solve.argtypes, ctypes.c_int]
        solve.restype = self._solve.restype
        self._solve = lambda *args: solve(*args, guide_gate)


def compare_arms(row, counts):
    old = row["original"]["certificate"]
    new = row["guided"]["certificate"]
    counts["roots"] += 1
    for label, certificate in (("original", old), ("guided", new)):
        if certificate is not None:
            counts[f"{label}_certificates"] += 1
            counts[f"{label}_six_visible"] += certificate["length"] == 6
            counts[f"{label}_rate_12"] += (
                certificate["plan"]["credit"] >= 3 * certificate["rows"]
            )
            counts[f"{label}_positive_both"] += (
                certificate["gain_at_three_per_row"] > 0
                and certificate["twice_generated_gain_at_two_and_half_per_row"] > 0
            )
    if old and new:
        same = new["length"] == old["length"]
        counts["both"] += 1
        counts["same_length_higher"] += (
            same and new["plan"]["credit"] > old["plan"]["credit"]
        )
        counts["same_length_lower"] += (
            same and new["plan"]["credit"] < old["plan"]["credit"]
        )
        counts["changed_length"] += not same
    elif old:
        counts["only_original"] += 1
    elif new:
        counts["only_guided"] += 1
    if row["group"] == "played":
        actual = row["played"]
        counts["actual_high"] += actual["credit"] >= 3 * actual["rows"]
        for label, certificate in (("original", old), ("guided", new)):
            matched = (
                certificate is not None and certificate["length"] == actual["length"]
            )
            preserved = matched and certificate["plan"]["credit"] >= actual["credit"]
            counts[f"{label}_actual_match"] += preserved
            counts[f"{label}_actual_high_match"] += (
                preserved and actual["credit"] >= 3 * actual["rows"]
            )
            counts[f"{label}_actual_uncovered"] += not matched


def unique_added(windows, excluded):
    distinct = {
        (r["seed"], result["end"]) for r, result in windows if result["extra_rows"]
    }
    mask = distinct - excluded
    novel = [(r, result) for r, result in windows if (r["seed"], result["end"]) in mask]
    packed = nonoverlap(novel)
    return dict(
        distinct_empty_ends=len(mask), disjoint=len(packed), ledger=economics(packed)
    )


def survey(data, modes, args):
    rules = shapes_and_kicks()
    groups = defaultdict(Counter)
    timings = defaultdict(list)
    cases, control, variant = [], [], []
    for game in data["episodes"]:
        trace = game["trajectory"]
        completed = {
            e["start"]: e for e in game["book"]["fallback_finishes"] if e["completed"]
        }
        for offset, board, bank, combo, pieces, _ in public_roots(game, rules):
            if bank < 4 or not pieces[1] or not any(board):
                continue
            actual = completed.get(offset + 1)
            if actual:
                group = "played"
            elif trace[offset]["decision_reason"] == "anytime_mcts":
                group = "mcts"
            else:
                continue
            lengths = tuple(sizes(board, len(trace) - offset))
            if not lengths:
                continue
            active, hold, *preview = pieces
            draws = (active, *preview)
            row = dict(
                seed=game["seed"],
                lock=offset + 1,
                group=group,
                bank=bank,
                pieces=pieces,
                combo=combo,
            )
            if actual:
                length = actual["length"]
                archived = ledger(trace[offset : offset + length], bank)
                if archived["credit"] != actual["credit"] or archived["ending_cells"]:
                    raise ValueError(
                        "Completed run does not match its actual key ledger"
                    )
                row["played"] = archived | {"length": length}
            ordered = modes if offset % 2 == 0 else modes[::-1]
            answers = {
                name: query(
                    solver, board, bank, combo, hold, draws, lengths, args.ms, args.gate
                )
                for name, solver in ordered
            }
            for name, (plan, calls, elapsed) in answers.items():
                timings[group, name].append(elapsed)
                if plan is not None:
                    verify(plan, board, bank, combo, hold, draws, rules)
                result = comparison(plan, game, offset, bank) if plan else None
                row[name] = dict(certificate=result, calls=calls, ms=elapsed)
                if result and group == "mcts":
                    (control if name == "original" else variant).append((row, result))
            compare_arms(row, groups[group])
            if group == "played" or any(row[n]["certificate"] for n, _ in modes):
                cases.append(row | {"board": board})
        print(
            game["seed"],
            {name: dict(stat) for name, stat in groups.items()},
            flush=True,
        )
    base_ends = {(r["seed"], v["end"]) for r, v in control if v["extra_rows"]}
    variant_ends = {(r["seed"], v["end"]) for r, v in variant if v["extra_rows"]}
    return dict(
        counts=groups,
        added=unique_added(variant, base_ends),
        lost=unique_added(control, variant_ends),
        timings={
            f"{group}/{arm}": dict(
                median=median(ms), p95=quantiles(ms, n=20)[18], maximum=max(ms)
            )
            for (group, arm), ms in timings.items()
        },
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "guided", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--ms", type=float, default=8)
    parser.add_argument("--gate", type=int, default=2)
    parser.add_argument("--guide-gate", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.ms <= 0 or min(args.gate, args.guide_gate) < 0:
        parser.error("Expected a fresh report and valid query bounds")
    modes = (
        ("original", ColumnPC(args.original)),
        ("guided", GuidedColumnPC(args.guided, args.guide_gate)),
    )
    reports = {}
    for source in args.sources:
        payload = source.read_bytes()
        reports[source.name] = dict(
            sha256=sha256(payload).hexdigest(),
            **survey(json.loads(payload), modes, args),
        )
    if "tensorflow" in sys.modules:
        raise RuntimeError("Unexpected TensorFlow import")
    with args.output.open("x") as output:
        json.dump(
            dict(
                ms=args.ms,
                gate=args.gate,
                guide_gate=args.guide_gate,
                reports=reports,
                libraries={
                    x: sha256(getattr(args, x).read_bytes()).hexdigest()
                    for x in ("original", "guided")
                },
            ),
            output,
            separators=(",", ":"),
        )
        output.write("\n")
    for key, value in reports.items():
        print(
            key,
            dict(value["counts"]),
            value["added"],
            value["lost"],
            value["timings"],
            flush=True,
        )


if __name__ == "__main__":
    main()
