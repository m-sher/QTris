"""Audit existing exact public PC6/7 certificates on first-party MCTS keyplay."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from bridge_teacher import Database, State, credit
from chain_audit import landing, payable, score, shapes_and_kicks
from chain_frontier import offline
from public_pc_bridge import routes, visible
from retro_book import revealed


HERE = Path(__file__).resolve().parent
TABLE = HERE / "near_pc4_recipes_table.bin"
RECIPES = HERE / "near_pc4_recipes.bin"


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def volume(board):
    return sum(int(row).bit_count() for row in board)


def lock_keys(keys):
    natural = tuple(key for key in keys if key != 11)
    if not natural or natural[-1] != 10 or natural.count(10) != 1:
        raise ValueError("Saved keys do not contain one terminal hard drop")
    return natural


def independent_step(board, active, hold, bank, combo, step, rules):
    keys = lock_keys(step["keys"])
    use_hold = keys[0] == 1
    played = hold if use_hold else active
    move, footprint = landing(board, played, keys[int(use_hold) :], rules)
    if step.get("move") and step["move"] != [int(use_hold), *move]:
        raise ValueError("Native and independent lock descriptors differ")
    board = board.copy()
    for row, column in footprint:
        board[row] |= 1 << column
    remaining = [row for row in board if row != 1023]
    clears = 40 - len(remaining)
    after = [0] * clears + remaining
    (post_bank, post_combo, attack), _, _ = score(
        clears, move[-1], not any(after), bank, combo
    )
    effects = step.get("effect", step.get("effects"))
    if after != step["board"] or [post_bank, post_combo, clears, attack, 0] != effects:
        raise ValueError("Independent geometry or scoring differs from the key ledger")
    return after, post_bank, post_combo, active if use_hold else hold


def public_roots(game, rules):
    steps = game["trajectory"]
    if len(steps) != game["locks"] or game["own_death"] or game["breaks"]:
        raise ValueError("Expected complete preserving MCTS keyplay")
    board, bank, combo = [0] * 40, -1, -1
    pieces = tuple(steps[0]["pieces_before"])
    remainder = revealed(0, (pieces[0], *pieces[2:]))
    for i, step in enumerate(steps):
        if tuple(step["pieces_before"]) != pieces:
            raise ValueError("Public preview history is discontinuous")
        active, hold, *preview = pieces
        after = tuple(step["pieces_after"])
        use_hold = lock_keys(step["keys"])[0] == 1
        advance = 1 + int(use_hold and not hold)
        known = (active, *preview)
        if (after[0], *after[2:-advance]) != known[advance:]:
            raise ValueError("Saved piece advancement differs from occupied/empty hold")
        yield i, board, bank, combo, pieces, remainder
        played = preview[0] if use_hold and not hold else active
        # An empty hold plays the next visible piece and still stores the old active.
        independent_hold = played if use_hold and not hold else hold
        board, bank, combo, _ = independent_step(
            board, active, independent_hold, bank, combo, step, rules
        )
        if after[1] != (active if use_hold else hold):
            raise ValueError("Saved held piece differs from keys")
        remainder = revealed(remainder, after[-advance:])
        pieces = after


def witness(end):
    steps = []
    while end.previous is not None:
        steps.append(end.last)
        end = end.previous
    return steps[::-1]


def verify_plan(start, draws, steps, rules):
    board, hold, bank, combo = start.board.tolist(), start.hold, start.bank, start.combo
    for i, (active, step) in enumerate(zip(draws, steps)):
        if (step["active"], step["hold"], step["raw_offset"]) != (active, hold, i):
            raise ValueError(
                "Certificate differs from known public active, hold, or cursor"
            )
        if step["effects"][0] < bank:
            raise ValueError("Certificate spends its active bank")
        board, bank, combo, hold = independent_step(
            board, active, hold, bank, combo, step, rules
        )
    if len(steps) > len(draws) or any(board):
        raise ValueError(
            "Certificate does not terminate empty in the known public horizon"
        )


def ledger(steps, bank):
    changes = [event.get("effect", event.get("effects")) for event in steps]
    rows = sum(effect[2] for effect in changes)
    generated = sum(effect[3] for effect in changes)
    delta = payable(changes[-1][0]) - payable(bank)
    return dict(
        rows=rows,
        generated=generated,
        net_bank=delta,
        credit=generated + delta,
        ending_cells=volume(steps[-1]["board"]),
        ending_combo=changes[-1][1],
    )


def search_eligible(board, pieces, rem, bank, cap):
    if not pieces[1] or bank < 4:
        return None
    draws = visible(pieces, rem)
    stock = volume(board)
    occupied = sum(bool(row) for row in board)
    for n in range(6, min(7, len(draws), cap) + 1):
        rows, residue = divmod(stock + 4 * n, 10)
        if not residue and occupied <= rows:
            return draws, n, rows
    return None


def survey(trace, engine, database, limits):
    original = trace.read_bytes()
    content = json.loads(original)
    if content["sims"] != 256 or "public-history" not in content["determinization"]:
        raise ValueError("Expected a public-information 256-simulation MCTS report")
    rules = shapes_and_kicks()
    games, aggregate = [], Counter()
    query_ms = []
    began = perf_counter()
    for game in content["episodes"]:
        counts, cases = Counter(), []
        trajectory = game["trajectory"]
        for i, board, bank, combo, pieces, perishable in public_roots(game, rules):
            root_data = search_eligible(
                board, pieces, perishable, bank, len(trajectory) - i
            )
            if root_data is None:
                continue
            draws, n, rows = root_data
            counts[f"material_h{n}"] += 1
            state = State(np.asarray(board, np.uint16), 0, pieces[1], bank, combo)
            started = perf_counter()
            ends = routes(engine, database, state, draws, n, limits)
            elapsed = (perf_counter() - started) * 1000
            query_ms.append(elapsed)
            if not ends:
                counts["no_witness_within_search"] += 1
                continue
            counts["witness"] += 1
            end = max(
                ends, key=lambda node: (credit(node), node.attack, node.hold == 6)
            )
            alternative = witness(end)
            if len(alternative) != n:
                raise ValueError("PC search finished at the wrong public horizon")
            verify_plan(state, draws, alternative, rules)
            actual = trajectory[i : i + n]
            found, baseline = ledger(alternative, bank), ledger(actual, bank)
            net = found["credit"] - baseline["credit"]
            generated = found["generated"] - baseline["generated"]
            extra_rows = found["rows"] - baseline["rows"]
            same_stock = extra_rows == 0
            if found["rows"] != rows or not same_stock == (
                not baseline["ending_cells"]
            ):
                raise ValueError(
                    "Equal endpoint occupancy disagrees with line conservation"
                )
            plan_first, factual_first = alternative[0], actual[0]
            plan_hold = (
                pieces[0] if lock_keys(plan_first["keys"])[0] == 1 else pieces[1]
            )
            changed_keys = lock_keys(plan_first["keys"]) != lock_keys(
                factual_first["keys"]
            )
            changed = (
                plan_first["board"] != factual_first["board"]
                or plan_first["effects"] != factual_first["effect"]
                or plan_hold != factual_first["pieces_after"][1]
            )
            admission = found["credit"] >= 3 * rows and elapsed < 1000 * limits.seconds
            same_stock_gain = same_stock and net > 0
            both_gain = generated > 0 and net > 0
            adjusted_total = net - 3 * extra_rows
            twice_adjusted_prod = 2 * generated - 5 * extra_rows
            counter = dict(
                admitted=admission,
                late_witness=elapsed >= 1000 * limits.seconds,
                admitted_changed_first=admission and changed,
                equal_stock=same_stock,
                equal_stock_gain=same_stock_gain,
                admitted_equal_stock_gain=admission and same_stock_gain,
                admitted_equal_stock_gain_changed_first=admission
                and same_stock_gain
                and changed,
                admitted_equal_stock_both_gain=admission
                and same_stock_gain
                and both_gain,
                admitted_adjusted_both_gain=admission
                and changed
                and adjusted_total > 0
                and twice_adjusted_prod > 0,
            )
            counts.update({k: int(v) for k, v in counter.items()})
            cases.append(
                dict(
                    lock=i + 1,
                    horizon=n,
                    public_pieces=pieces,
                    public_remainder=perishable,
                    board=board,
                    bank=bank,
                    combo=combo,
                    actual=baseline,
                    certificate=found,
                    total_gain=net,
                    generated_gain=generated,
                    extra_rows=extra_rows,
                    total_gain_after_stock_charge=adjusted_total,
                    twice_generated_gain_after_stock_charge=twice_adjusted_prod,
                    same_endpoint_hold=end.hold == actual[-1]["pieces_after"][1],
                    changed_first=changed,
                    changed_keys=changed_keys,
                    query_ms=elapsed,
                    **counter,
                    route=alternative,
                )
            )
        aggregate.update(counts)
        games.append(
            dict(
                seed=game["seed"], locks=game["locks"], counts=dict(counts), cases=cases
            )
        )
    return dict(
        path=str(trace),
        source_sha256=sha256(original).hexdigest(),
        counts=dict(aggregate),
        query_ms=dict(
            zip(
                ("median", "p95", "max"),
                np.percentile(query_ms, (50, 95, 100)).tolist(),
            )
        )
        if query_ms
        else None,
        seconds=perf_counter() - began,
        games=games,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("trace", type=Path, nargs="+")
    p.add_argument("--table", type=Path, default=TABLE)
    p.add_argument("--recipes", type=Path, default=RECIPES)
    p.add_argument("--query-ms", type=float, default=18)
    p.add_argument("--width", type=int, default=48)
    args = p.parse_args()
    if args.output.exists() or not 0 < args.query_ms < np.inf or args.width < 1:
        p.error("Expected fresh output and positive bounded search")
    engine = offline().native_modules()[0](max_holes=50)
    db = Database(args.table, args.recipes, 4)
    options = SimpleNamespace(
        width=args.width,
        batch=8,
        nodes=100_000,
        seconds=args.query_ms / 1000,
        suffix_width=32,
    )
    reports = [survey(trace, engine, db, options) for trace in args.trace]
    with args.output.open("x") as output:
        json.dump(
            dict(
                scope="Selected hindsight diagnostics on public full-horizon certificates, with no policy rollouts",
                options=vars(options),
                reverse_table_sha256=digest(args.table),
                recipes_sha256=digest(args.recipes),
                reports=reports,
            ),
            output,
            indent=2,
            allow_nan=False,
        )
    for row in reports:
        print(row["path"], row["counts"], row["query_ms"], flush=True)


if __name__ == "__main__":
    main()
