"""Enumerate the public reveal tree with a terminal payoff for completed cycles."""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import shapes_and_kicks
from mcts_pc_options import public_roots
from retro_bellman import reveal_sequences
from retro_bellman_anytime import NativeAnytime
from retro_book import score_lock
from retro_close import load_overlay
from retro_merge import MergedBook, board_key
from retro_transforms import load_transforms
from retro_warm import PackedBook, load_library


def reference(book, node, visible, mask, hold, combo, prior, restrict=None):
    @cache
    def solve(node, visible, mask, hold, combo, earned, first):
        depth, _ = book.nodes[node]
        if depth == 10:
            return (2 + max(0, min(earned, 32) - 10), 1, earned, int(earned >= 12))
        options = book.choices(
            (node,), visible[0], visible[1] if len(visible) > 1 else 0, hold
        )
        best = (0, 0, 0, 0)
        for action in options:
            if first and restrict is not None and action != restrict:
                continue
            _, after_combo, hit = score_lock(4, combo, action.lines, action.base)
            known = visible[1:]
            add = int(len(known) < min(6, 9 - depth))
            totals = [0] * 4
            for drawn, rem in reveal_sequences(mask, add):
                outcome = solve(
                    action.states[0],
                    known + drawn,
                    rem,
                    action.held,
                    after_combo,
                    earned + hit + bool(action.lines),
                    False,
                )
                for i, n in enumerate(outcome):
                    totals[i] += n
            best = max(best, tuple(totals))
        return best

    return solve(
        node, visible[: 10 - book.nodes[node][0]], mask, hold, combo, prior, True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    raw = (here / "retro_capture192_book.json").read_bytes()
    graph = MergedBook(json.loads(raw))
    closure = here / "retro_closure_full01.json.gz"
    load_overlay(graph, closure, sha256(raw).hexdigest())
    load_transforms(
        graph,
        here / "retro_retile_closed2649_01.json.gz",
        sha256(raw).hexdigest(),
        sha256(closure.read_bytes()).hexdigest(),
    )
    packed = PackedBook(graph)
    index = {v: i for i, v in enumerate(graph.nodes)}
    rules = shapes_and_kicks()
    evidence = []
    with NativeAnytime(load_library(args.library), packed) as oracle:
        for g in json.loads(args.trace.read_bytes())["episodes"]:
            roots = list(public_roots(g, rules))
            starts = [
                a["start_lock"] - 1
                for a in g["book"]["attempts"]
                if a["mature"] and a["completed"] and not a["repair_locks"]
            ]
            if not starts:
                continue
            start = starts[0]
            for depth in (2, 3, 5, 8):
                _, board, bank, combo, pieces, mask = roots[start + depth]
                node = index[depth, board_key(board)]
                visible = (pieces[0], *pieces[2:])
                for prior in (0, 6, 15):
                    action, report = oracle.decide(
                        (node,),
                        visible,
                        mask,
                        pieces[1],
                        bank,
                        combo,
                        32 - prior,
                        deadline=perf_counter() + 3,
                        nodes=10_000_000,
                    )
                    if report["stopped"] or not action:
                        raise ValueError("Expected feasible exact source route")
                    optimal = reference(
                        graph, node, visible, mask, pieces[1], combo, prior
                    )
                    selected = reference(
                        graph, node, visible, mask, pieces[1], combo, prior, action
                    )
                    if selected != optimal or selected[1:] != (
                        report["completed_suffixes"],
                        report["successful_credit"] + prior * selected[1],
                        report["target_suffixes"],
                    ):
                        raise ValueError(
                            (g["seed"], depth, prior, optimal, selected, report)
                        )
                    evidence.append(
                        dict(
                            seed=g["seed"],
                            lock=start + depth + 1,
                            prior=prior,
                            worlds=report["total_future_suffixes"],
                            value=optimal,
                            keys=action.keys,
                        )
                    )
    args.out.write_text(json.dumps(dict(checks=evidence), indent=2) + "\n")


if __name__ == "__main__":
    main()
