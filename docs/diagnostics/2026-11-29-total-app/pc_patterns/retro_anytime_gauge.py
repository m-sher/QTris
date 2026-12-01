"""Check complete-edge certificates on archived warm roots of the prefix graph."""

import argparse
from collections import Counter
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

import numpy as np

from chain_audit import shapes_and_kicks
from mcts_pc_options import public_roots
from retro_bellman_anytime import NativeAnytime, effect
from retro_close import load_overlay, payload
from retro_cold import NativePublic, compare_exact
from retro_merge import MergedBook
from retro_prefix_cover import load_prefix
from retro_warm import PackedBook, load_library


def warm_roots(source, count):
    rules = shapes_and_kicks()
    unique, distinct, rest = set(), [], []
    for game in json.loads(source.read_bytes())["episodes"]:
        first = True
        for i, board, bank, combo, pieces, mask in public_roots(game, rules):
            if any(board) or bank < 4 or not pieces[1] or game["locks"] - i < 10:
                continue
            active, hold, *preview = pieces
            context = (active, *preview), mask, hold, bank, combo
            if context in unique:
                continue
            unique.add(context)
            row = dict(seed=game["seed"], lock=i + 1, public=context)
            (distinct if first else rest).append(row)
            first = False
    return (distinct + rest)[:count]


def packed_graphs(book_path, closure, prefix):
    data, digest = payload(book_path)
    base = MergedBook(data)
    load_overlay(base, closure, digest)
    large = MergedBook(data)
    load_overlay(large, closure, digest)
    load_prefix(large, prefix, digest, sha256(closure.read_bytes()).hexdigest())
    return PackedBook(base), PackedBook(large)


def constrained(packed, node, edge):
    depths, size, offsets, edges, profile_offsets, profiles = packed.arrays
    lo, hi = 14 * node, 14 * (node + 1)
    start, stop = int(offsets[lo]), int(offsets[hi])
    if not start <= edge < stop:
        raise ValueError("Selected edge belongs to another root")
    branch = np.searchsorted(offsets, edge, side="right") - 1
    forced = copy(packed)
    forced.actions = (
        *packed.actions[:start],
        packed.actions[edge],
        *packed.actions[stop:],
    )
    reshaped = offsets.copy()
    reshaped[lo : branch + 1] = start
    reshaped[branch + 1 : hi + 1] = start + 1
    reshaped[hi + 1 :] -= stop - start - 1
    forced.arrays = (
        depths,
        size,
        reshaped,
        np.concatenate((edges[:start], edges[edge : edge + 1], edges[stop:])),
        profile_offsets,
        profiles,
    )
    return forced


def query(plan_type, library, packed, public, args, ms, nodes, **extra):
    with plan_type(library, packed, args.cache_bits) as planner:
        return planner.decide(
            packed.book.roots,
            *public,
            args.target,
            deadline=perf_counter() + ms / 1000,
            nodes=nodes,
            **extra,
        )


def check(packed, library, public, args, selected, proof_cache, full):
    action, report = selected
    if report["stopped"] is None and full[1]["stopped"] is None:
        compare_exact(report, full[1])
        if action != full[0]:
            raise ValueError("Completed anytime root differs from exhaustive choice")
    if action is None:
        if report.get("partial") or (
            report["stopped"] and "completed_suffixes" in report
        ):
            raise ValueError("Stopped query reported incomplete action evidence")
        return "none"
    if report["stopped"] is None:
        return "exhaustive"
    edge = report["edge"]
    if edge not in proof_cache:
        only = constrained(packed, packed.book.roots[0], edge)
        proof_cache[edge] = query(
            NativePublic, library, only, public, args, args.exact_ms, args.exact_nodes
        )
    forced_action, forced_report = proof_cache[edge]
    compare_exact(report | {"stopped": None}, forced_report)
    if not report["partial"] or forced_action != action:
        raise ValueError("Bounded edge disagrees with original single-edge solve")
    return "forced_edge_exact"


def run(queries, small, large, legacy, anytime, args):
    rows = []
    node_certificate = None
    for i, root in enumerate(queries):
        public = root["public"]
        base_action, base = query(
            NativePublic, legacy, small, public, args, args.exact_ms, args.exact_nodes
        )
        full = query(
            NativePublic, legacy, large, public, args, args.exact_ms, args.exact_nodes
        )
        forced, modes = {}, {}
        for ms in args.ms:
            exact_action, exact = query(
                NativePublic, legacy, large, public, args, ms, args.nodes
            )
            if exact["stopped"] is None and full[1]["stopped"] is None:
                compare_exact(exact, full[1])
            modes[ms] = {
                "legacy": exact
                | dict(
                    has_action=exact_action is not None,
                    matches_full=exact_action is not None and full[0] == exact_action,
                )
            }
            labels = (("geometry", None), ("small_hint", base_action))
            for label, hint in labels if i % 2 == 0 else labels[::-1]:
                selected = query(
                    NativeAnytime,
                    anytime,
                    large,
                    public,
                    args,
                    ms,
                    args.nodes,
                    preferred=hint,
                )
                proof = check(large, legacy, public, args, selected, forced, full)
                action, report = selected
                modes[ms][label] = report | dict(
                    proof=proof,
                    has_action=action is not None,
                    matches_full=action is not None and full[0] == action,
                    matches_small_effect=action is not None
                    and effect(action) == effect(base_action),
                )
                if node_certificate is None and report.get("partial"):
                    by_nodes = query(
                        NativeAnytime,
                        anytime,
                        large,
                        public,
                        args,
                        args.exact_ms,
                        report["computed"],
                        preferred=hint,
                    )
                    if by_nodes[1]["stopped"] == "nodes" and by_nodes[0] is not None:
                        node_certificate = dict(
                            seed=root["seed"],
                            lock=root["lock"],
                            proof=check(
                                large, legacy, public, args, by_nodes, forced, full
                            ),
                            result=by_nodes[1],
                        )
        if i == 0:
            none, limited = query(
                NativeAnytime,
                anytime,
                large,
                public,
                args,
                args.exact_ms,
                1,
                preferred=base_action,
            )
            if (
                none is not None
                or limited["stopped"] != "nodes"
                or "completed_suffixes" in limited
            ):
                raise ValueError(
                    "Node limit before the first root proof released an action"
                )
        rows.append(root | dict(small=base, exhaustive=full[1], budgets=modes))
        print(
            i + 1,
            root["seed"],
            root["lock"],
            round(full[1]["milliseconds"], 1),
            [
                (ms, {m: p.get("proof", p["stopped"]) for m, p in b.items()})
                for ms, b in modes.items()
            ],
            flush=True,
        )
    return rows, node_certificate


def summary(rows, budgets):
    def metrics(ms, mode):
        pairs = [(row["budgets"][ms][mode], row["exhaustive"]) for row in rows]
        results = [r for r, _ in pairs]
        released = [(r, p) for r, p in pairs if r["has_action"]]
        matched_proof = [(r, p) for r, p in released if p["stopped"] is None]
        return dict(
            released=len(released),
            partial=sum(r.get("partial", False) for r in results),
            exact=sum(r["stopped"] is None for r in results),
            warm_admissible=sum(r["target_suffixes"] > 0 for r, _ in released),
            matches_full=sum(r.get("matches_full", False) for r in results),
            root_edge_median=median(r.get("evaluated_root_edges", 0) for r in results),
            median_ms=median(r["milliseconds"] for r in results),
            status=Counter(r["stopped"] or "exact" for r in results),
            returned_after_cutoff=sum(
                r.get("returned_after_cutoff", False) for r in results
            ),
            mean_target_probability_gap=mean(
                p["target_probability"] - r["target_probability"]
                for r, p in matched_proof
            )
            if matched_proof
            else None,
            mean_completion_probability_gap=mean(
                p["completion_probability"] - r["completion_probability"]
                for r, p in matched_proof
            )
            if matched_proof
            else None,
        )

    return {
        ms: {mode: metrics(ms, mode) for mode in ("legacy", "geometry", "small_hint")}
        for ms in budgets
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "closure", "prefix", "legacy", "anytime", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--ms", type=float, nargs="+", default=(40, 75))
    parser.add_argument("--exact-ms", type=float, default=2000)
    parser.add_argument("--nodes", type=int, default=750_000)
    parser.add_argument("--exact-nodes", type=int, default=6_000_000)
    parser.add_argument("--cache-bits", type=int, default=19)
    parser.add_argument("--target", type=int, default=12)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.count < 1
        or min(args.ms) <= 0
        or args.exact_ms <= max(args.ms)
    ):
        parser.error("Expected a fresh report, positive count and increasing budgets")
    queries = warm_roots(args.source, args.count)
    if len(queries) != args.count:
        parser.error("Fewer natural warm roots than requested")
    small, large = packed_graphs(args.book, args.closure, args.prefix)
    print("packed", small.book.stats(), large.book.stats(), flush=True)
    rows, node_certificate = run(
        queries,
        small,
        large,
        load_library(args.legacy),
        load_library(args.anytime),
        args,
    )
    if "tensorflow" in sys.modules:
        raise RuntimeError("Unexpected TensorFlow import")
    report = dict(
        settings={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        hashes={
            k: sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("book", "closure", "prefix", "legacy", "anytime", "source")
        },
        small=small.book.stats(),
        large=large.book.stats(),
        rows=rows,
        node_certificate=node_certificate,
        summary=summary(rows, args.ms),
    )
    with args.output.open("x") as output:
        json.dump(report, output, separators=(",", ":"))
        output.write("\n")
    print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
