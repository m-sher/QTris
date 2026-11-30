"""Measure scoring slack on paths that rejoin an observed exact gameplay state."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from chain_audit import shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import digest, ledger, public_roots
from retro_surface_returns import SurfaceReturns


def best_windows(windows, horizon):
    endings = defaultdict(list)
    for start, end, gain, plan in windows:
        endings[end].append((start, gain, plan))
    scores = [0] * (horizon + 1)
    choices = {}
    for end in range(1, horizon + 1):
        scores[end] = scores[end - 1]
        for start, gain, plan in endings[end]:
            if scores[end] < scores[start] + gain:
                scores[end] = scores[start] + gain
                choices[end] = (start, gain, plan)
    result = []
    end = horizon
    while end:
        if end in choices:
            start, gain, plan = choices[end]
            result.append((start, end, gain, plan))
            end = start
        else:
            end -= 1
    return result[::-1]


def audit(game, solver, rules, environment, args):
    trace = game["trajectory"]
    counts, gains = Counter(), []
    for start, board, bank, combo, pieces, _ in public_roots(game, rules):
        if not pieces[1] or bank < 4 or not any(board):
            continue
        for depth in args.depth:
            if depth > len(pieces) - 1 or start + depth > len(trace):
                continue
            end = start + depth
            window = trace[start:end]
            actual = ledger(window, bank)
            if not actual["rows"]:
                continue
            last = window[-1]
            final = (depth, last["pieces_after"][1], *last["effect"][:2])
            status, plans, _, _ = solver.query(
                board, last["board"], pieces, bank, combo, args, endpoint=final
            )
            counts["queries"] += 1
            counts[status] += 1
            if "any_hold" not in plans:
                if status == "exact":
                    raise ValueError(
                        f"Search excluded the factual witness at {game['seed']}/{start}/{depth}"
                    )
                continue
            counts["found"] += 1
            plan = plans["any_hold"]
            if status == "exact" and plan["generated"] < actual["generated"]:
                raise ValueError("Exhausted search missed a known score")
            gain = plan["generated"] - actual["generated"]
            if gain > 0:
                counts["improved"] += 1
                gains.append((start, end, gain, plan))
    selected = best_windows(gains, len(trace))
    extra = sum(gain for _, _, gain, _ in selected)
    stitched = list(trace)
    windows = []
    for start, end, gain, plan in selected:
        hold = trace[start]["pieces_before"][1]
        for index, step in enumerate(plan["steps"], start):
            before = trace[index]["pieces_before"].copy()
            after = trace[index]["pieces_after"].copy()
            before[1], after[1] = hold, step["hold"]
            hold = after[1]
            stitched[index] = dict(
                keys=step["keys"] + [11] * (15 - len(step["keys"])),
                effect=step["effects"],
                board=step["board"],
                pieces_before=before,
                pieces_after=after,
            )
        windows.append(
            dict(
                start=start,
                end=end,
                gain=gain,
                keys=[step["keys"] for step in plan["steps"]],
            )
        )
    locks = verify_keys(
        dict(
            game, trajectory=stitched, realized_attack=game["realized_attack"] + extra
        ),
        environment,
        rules,
    )
    return dict(
        seed=game["seed"],
        counts=counts,
        generated=game["realized_attack"],
        bank=game["cashable_terminal_surge_potential"],
        extra=extra,
        verified=locks,
        windows=windows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth", type=int, nargs="+", default=[3, 4, 5, 6])
    parser.add_argument("--ms", type=float, default=8)
    parser.add_argument("--nodes", type=int, default=200000)
    args = parser.parse_args()
    rules, environment = shapes_and_kicks(), core()
    solver = SurfaceReturns(args.library, endpoint=True)
    results = []
    for trace in args.traces:
        for game in json.loads(trace.read_bytes())["episodes"]:
            row = audit(game, solver, rules, environment, args)
            results.append(row)
            print(row["seed"], row["extra"], row["counts"], flush=True)
    args.out.write_text(
        json.dumps(
            dict(
                library_sha256=digest(args.library),
                traces={p.name: digest(p) for p in args.traces},
                depth=args.depth,
                ms=args.ms,
                nodes=args.nodes,
                games=results,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
