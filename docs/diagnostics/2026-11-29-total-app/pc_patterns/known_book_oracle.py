"""Search complete reset chains using exact PC10 graph edges and the known stream."""

import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import (
    PIECES,
    audit,
    landing,
    payable,
    score,
    seed_draws,
    shapes_and_kicks,
)
from retro_bellman import PIECE_UNITS, inventory_profiles
from retro_book import LOCKS, score_lock
from retro_merge import MergedBook


def search(book, profiles, raw, cap):
    @cache
    def inventories(draw, hold, remaining):
        total = sum(PIECE_UNITS[piece] for piece in raw[draw : draw + remaining])
        total += PIECE_UNITS[hold or raw[draw + remaining]]
        return tuple(total - unit for unit in PIECE_UNITS[1:] if total & (31 * unit))

    @cache
    def segment(node, draw, hold, bank, combo):
        if book.done((node,)):
            return {(draw, hold, bank, combo): 0}
        remaining = LOCKS - book.nodes[node][0]
        if not any(
            count in profiles[node] for count in inventories(draw, hold, remaining)
        ):
            return {}
        best = {}
        for action in book.choices((node,), raw[draw], raw[draw + 1], hold):
            child, attack = advance(action, draw, bank, combo)
            for endpoint, future in segment(*child).items():
                best[endpoint] = max(best.get(endpoint, -1), attack + future)
        return best

    (root,) = book.roots
    initial = (0, 0, -1, -1)
    layers = [{initial: (0, None)}]
    best_by_lock = {}
    for locks in range(LOCKS, cap + 1, LOCKS):
        following = {}
        for incoming, (gross, _) in layers[-1].items():
            for outgoing, attack in segment(root, *incoming).items():
                if outgoing not in following or following[outgoing][0] < gross + attack:
                    following[outgoing] = gross + attack, incoming
        if not following:
            break
        layers.append(following)
        best_by_lock[locks] = dict(
            contexts=len(following),
            best_credit=max(
                gross + payable(ctx[2]) for ctx, (gross, _) in following.items()
            ),
        )
    ending, (gross, _) = max(
        layers[-1].items(), key=lambda value: value[1][0] + payable(value[0][2])
    )
    completed = (len(layers) - 1) * LOCKS
    credit = gross + payable(ending[2])
    outcome = dict(
        completed_locks=completed,
        reached_cap=completed == cap,
        gross_attack=gross,
        terminal_bank=ending[2],
        terminal_payable=payable(ending[2]),
        total_credit=credit,
        total_app=credit / completed if completed else None,
        target_at_cap=completed == cap and credit * 5 >= completed * 6,
        checkpoints=best_by_lock,
        cached_states=segment.cache_info().currsize,
    )
    routes = []
    if outcome["target_at_cap"]:
        for depth in range(len(layers) - 1, 0, -1):
            gross, incoming = layers[depth][ending]
            attack = gross - layers[depth - 1][incoming][0]
            cursor = (root, *incoming)
            route = []
            while not book.done((cursor[0],)):
                node, draw, hold, bank, combo = cursor
                for action in book.choices((node,), raw[draw], raw[draw + 1], hold):
                    child, earned = advance(action, draw, bank, combo)
                    remainder = segment(*child).get(ending)
                    if remainder is not None and earned + remainder == attack:
                        route.append(action)
                        cursor, attack = child, remainder
                        break
                else:
                    raise RuntimeError("Cached graph score has no executable route")
            if cursor[1:] != ending or attack:
                raise RuntimeError("Graph traceback ended in a different context")
            routes.append(route)
            ending = incoming
    segment.cache_clear()
    return outcome, routes[::-1]


def advance(action, draw, bank, combo):
    new_bank, new_combo, attack = score_lock(bank, combo, action.lines, action.base)
    return (
        action.states[0],
        draw + action.consumed,
        action.held,
        new_bank,
        new_combo,
    ), attack


def context(draw, hold, bank, combo):
    return dict(draw=draw, hold=hold, bank=bank, combo=combo)


def materialize(raw, routes, rules):
    board = [0] * 40
    draw = hold = 0
    bank = combo = -1
    result = []
    totals = Counter()
    for segment_index, route in enumerate(routes, 1):
        incoming = context(draw, hold, bank, combo)
        attack = 0
        steps = []
        for action in route:
            active = raw[draw]
            swap = action.keys[0] == 1
            kind = (hold or raw[draw + 1]) if swap else active
            new_hold = active if swap else hold
            advance_by = 1 + int(swap and not hold)
            descriptor, cells = landing(board, kind, action.keys[int(swap) :], rules)
            for row, col in cells:
                board[row] |= 1 << col
            remaining = [row for row in board if row != 1023]
            lines = len(board) - len(remaining)
            board = [0] * lines + remaining
            pc = bool(lines and not any(board))
            (after_bank, after_combo, generated), base, difficult = score(
                lines, descriptor[-1], pc, bank, combo
            )
            if (
                list(action.board) != board[40 - len(action.board) :]
                or any(board[: 40 - len(action.board)])
                or lines != action.lines
                or after_bank < bank
                or (after_bank, after_combo, generated)
                != score_lock(bank, combo, lines, action.base)
                or advance_by != action.consumed
                or new_hold != action.held
            ):
                raise RuntimeError("Graph edge failed independent key and score replay")
            draw += advance_by
            bank, combo, hold = after_bank, after_combo, new_hold
            attack += generated
            totals["perfect_clears"] += pc
            totals["productive_attack"] += generated if difficult else 0
            totals["ordinary_attack"] += generated if not difficult else 0
            totals["combo_uplift"] += generated - base if difficult else 0
            totals["difficult_clears"] += difficult
            totals["ordinary_clears"] += bool(lines and not difficult)
            steps.append(
                dict(
                    move=(int(swap), *descriptor),
                    keys=(*action.keys, *([11] * (15 - len(action.keys)))),
                    effect=(bank, combo, lines, generated, 0),
                    after=board.copy(),
                )
            )
        delta = payable(bank) - payable(incoming["bank"])
        result.append(
            dict(
                lock=segment_index * LOCKS,
                locks=LOCKS,
                incoming=incoming,
                outgoing=context(draw, hold, bank, combo),
                realized_attack=attack,
                payable_bank_growth=delta,
                credit=attack + delta,
                source="exact_merged_book_known_stream",
                steps=steps,
            )
        )
    totals["bank_breaks"] = 0
    return result, dict(totals), draw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("paths", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--locks", type=int, default=100)
    args = parser.parse_args()
    if (
        args.paths.exists()
        or args.report.exists()
        or args.paths == args.report
        or args.locks <= 0
        or args.locks % LOCKS
        or not 1 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
    ):
        parser.error(
            "Expected two fresh output files, valid seeds and a multiple of ten locks"
        )
    began = perf_counter()
    source = args.book.read_bytes()
    data = json.loads(source)
    cohort = range(args.seed, args.seed + args.games)
    discovery = set(data.get("discovery_seeds", ())) | set(
        data.get("capture", {}).get("discovery_seeds", ())
    )
    if any(seed in discovery for seed in cohort):
        parser.error("Cohort overlaps book discovery")
    book = MergedBook(data)
    profiles = inventory_profiles(book)
    bootstrap_seconds = perf_counter() - began
    rules = shapes_and_kicks()
    settings = dict(
        method=__doc__,
        visibility="Offline only. The oracle sees the complete seeded piece stream.",
        book_sha256=sha256(source).hexdigest(),
        graph=book.stats(),
        settings={
            key: str(val) if isinstance(val, Path) else val
            for key, val in vars(args).items()
        },
    )
    outcomes = []
    with args.paths.open("x") as path_output:
        path_output.write(json.dumps(settings) + "\n")
        for seed in cohort:
            started = perf_counter()
            raw_str = seed_draws(seed, args.locks + 12)
            raw = tuple(map(PIECES.index, raw_str))
            summary, routes = search(book, profiles, raw, args.locks)
            if routes:
                segments, scoring, draw = materialize(raw, routes, rules)
                result = dict(
                    seed=seed,
                    **summary,
                    productive_app=scoring["productive_attack"] / args.locks,
                    scoring=scoring,
                    raw=raw_str[: draw + 6],
                    segments=segments,
                    real_replay=False,
                    verified_scalar_key_replay=True,
                )
                audit(json.loads(json.dumps(result)))
                path_output.write(json.dumps(result, separators=(",", ":")) + "\n")
                path_output.flush()
            row = dict(seed=seed, seconds=perf_counter() - started, **summary)
            outcomes.append(row)
            print(
                seed, row["completed_locks"], row["total_app"], bool(routes), flush=True
            )
    counts = Counter(
        "accepted"
        if row["target_at_cap"]
        else "under_target"
        if row["reached_cap"]
        else "stalled"
        for row in outcomes
    )
    with args.report.open("x") as report:
        json.dump(
            dict(
                settings,
                bootstrap_seconds=bootstrap_seconds,
                counts=counts,
                outcomes=outcomes,
            ),
            report,
            indent=2,
        )
        report.write("\n")
    print(dict(counts), "wall seconds", perf_counter() - began, flush=True)


if __name__ == "__main__":
    main()
