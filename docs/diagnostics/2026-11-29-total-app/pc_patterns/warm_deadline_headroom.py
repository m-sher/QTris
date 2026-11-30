"""Measure the exact graph headroom left by a partial warm-root query."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import shapes_and_kicks
from mcts_pc_options import lock_keys, public_roots
from retro_bellman_anytime import NativeAnytime, effect
from retro_close import load_overlay
from retro_merge import MergedBook
from retro_transforms import load_transforms
from retro_warm import PackedBook, load_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    raw = (here / "retro_capture192_book.json").read_bytes()
    closure = here / "retro_closure_full01.json.gz"
    overlay = here / "retro_retile_closed2649_01.json.gz"
    book = MergedBook(json.loads(raw))
    base = sha256(raw).hexdigest()
    load_overlay(book, closure, base)
    closure_id = sha256(closure.read_bytes()).hexdigest()
    overlay_id = sha256(overlay.read_bytes()).hexdigest()
    load_transforms(book, overlay, base, closure_id)
    packed = PackedBook(book)
    library_id = sha256(args.library.read_bytes()).hexdigest()
    oracle = NativeAnytime(load_library(args.library), packed)
    rules = shapes_and_kicks()
    cases = []
    for path in args.traces:
        trace = json.loads(path.read_bytes())
        if [
            trace[k]
            for k in ("book_sha256", "overlay_sha256", "boundary_overlay_sha256")
        ] != [base, closure_id, overlay_id]:
            raise ValueError("Archived graph differs")
        if trace["library_sha256"] != library_id:
            raise ValueError("Exhaustive planner differs from the live planner")
        for game in trace["episodes"]:
            partials = {
                q["lock"]: q for q in game["book"]["queries"] if q.get("partial")
            }
            for i, board, bank, combo, pieces, remainder in public_roots(game, rules):
                q = partials.get(i + 1)
                if not q:
                    continue
                if (
                    any(board)
                    or not q["mature"]
                    or not q["entering"]
                    or q["target"] != 12
                ):
                    raise ValueError("Expected mature empty warm entry")
                active, hold, *preview = pieces
                old = packed.action(q["edge"], active, hold)
                if tuple(q["keys"]) != old.keys:
                    raise ValueError("Old action differs from the saved graph edge")
                played = game["trajectory"][i]
                if (
                    played["decision_reason"] != "pc_book_warm"
                    or lock_keys(played["keys"]) != old.keys
                    or game["timings"][i] > trace["deadline_ms"]
                    or q["evidence_scope"] != "chosen_edge_exact"
                ):
                    raise ValueError(
                        "Partial query differs from the timely played edge"
                    )
                best, full = oracle.decide(
                    book.roots,
                    (active, *preview),
                    remainder,
                    hold,
                    bank,
                    combo,
                    12,
                    deadline=perf_counter() + 8,
                    nodes=40_000_000,
                )
                if (
                    full.get("stopped")
                    or full.get("partial")
                    or full["total_future_suffixes"] != q["total_future_suffixes"]
                ):
                    raise ValueError(
                        "Exhaustive public query did not resolve the same world support"
                    )
                if full["target_suffixes"] < q["target_suffixes"]:
                    raise ValueError(
                        "Complete solve lost a previously proved target world"
                    )
                keys = [
                    "total_future_suffixes",
                    "completed_suffixes",
                    "target_suffixes",
                    "attempted_locks",
                    "attempted_credit",
                    "successful_credit",
                ]
                cases.append(
                    dict(
                        source=path.name,
                        seed=game["seed"],
                        lock=i + 1,
                        changed=effect(old) != effect(best),
                        selected={k: q[k] for k in keys},
                        full={k: full[k] for k in keys},
                        old_keys=old.keys,
                        new_keys=best.keys,
                    )
                )
    oracle.close()
    args.output.write_text(
        json.dumps(
            dict(
                library_sha256=library_id,
                traces={
                    p.name: sha256(p.read_bytes()).hexdigest() for p in args.traces
                },
                cases=cases,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
