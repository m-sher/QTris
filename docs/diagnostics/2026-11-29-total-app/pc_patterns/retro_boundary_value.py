"""Audit selectable PC10 exit contexts at saved public depth-eight and depth-nine positions."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np

from chain_audit import PIECES, landing, score, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from retro_book import LOCKS, payable, revealed, score_lock
from retro_close import load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook
from retro_public_chain import observed
from retro_warm import PackedBook, load_library


def visible(pieces):
    return pieces[0], *pieces[2:]


@dataclass(frozen=True)
class Point:
    seed: int
    depth: int
    node: int
    lock: int
    draw: int
    hold: int
    bank: int
    combo: int
    shown: tuple
    remainder: int
    factual: tuple
    next_completed: bool
    prior_keys: tuple


def points(archive):
    for row in archive["rows"]:
        row = row.get("paired_exact", row)
        trace = row["steps"]
        if not trace:
            continue
        draw = 0
        mask = revealed(0, visible(trace[0]["pieces"]))
        bank = combo = -1
        for i, step in enumerate(trace):
            depth = i % LOCKS
            cycle = i // LOCKS
            if cycle < len(row["cycles"]) and depth in (8, 9):
                future = trace[i : (cycle + 1) * LOCKS]
                yield Point(
                    row["seed"],
                    depth,
                    step["node_before"],
                    i,
                    draw,
                    step["pieces"][1],
                    bank,
                    combo,
                    visible(step["pieces"]),
                    mask,
                    tuple(tuple(lock["keys"]) for lock in future),
                    cycle + 1 < len(row["cycles"]),
                    tuple(tuple(lock["keys"]) for lock in trace[:i]),
                )
            advance = step["draw_advance"]
            draw += advance
            mask = revealed(mask, visible(step["pieces_after"])[-advance:])
            bank, combo = step["effects"][:2]


def exit_routes(book, point):
    visited, ends = [], {}

    def expand(node, cursor, hold, bank, combo, attack, path):
        if book.done((node,)):
            exit = cursor, hold, bank, combo
            credit = attack + payable(bank) - payable(point.bank)
            visited.append((exit, credit, path))
            actual = ends.get(exit)
            if actual is None or credit > actual[0]:
                ends[exit] = credit, path
            return
        for action in book.choices(
            (node,), point.shown[cursor], point.shown[cursor + 1], hold
        ):
            post_bank, post_combo, generated = score_lock(
                bank, combo, action.lines, action.base
            )
            expand(
                action.states[0],
                cursor + action.consumed,
                action.held,
                post_bank,
                post_combo,
                attack + generated,
                (*path, action),
            )

    expand(point.node, 0, point.hold, point.bank, point.combo, 0, ())
    factual = [
        (exit, credit, path)
        for exit, credit, path in visited
        if tuple(action.keys for action in path) == point.factual
    ]
    if len(factual) != 1:
        raise RuntimeError(
            "Archived exact endpoint did not match a unique graph suffix"
        )
    return visited, ends, factual[0]


def verify(book, point, exit, credit, path, rules):
    board = book.nodes[point.node][1]
    board = (0,) * (40 - len(board)) + board
    cursor, hold, bank, combo, generated = 0, point.hold, point.bank, point.combo, 0
    for action in path:
        swap = action.keys[0] == 1
        active = point.shown[cursor]
        piece = (hold or point.shown[cursor + 1]) if swap else active
        desc, cells = landing(board, piece, action.keys[int(swap) :], rules)
        updated = list(board)
        for y, x in cells:
            updated[y] |= 1 << x
        retained = tuple(row for row in updated if row != 1023)
        clears = 40 - len(retained)
        board = (0,) * clears + retained
        (bank, combo, attack), _, _ = score(
            clears, desc[-1], not any(board), bank, combo
        )
        assert action.lines == clears
        assert board == (0,) * (40 - len(action.board)) + action.board
        consumed = 1 + int(swap and not hold)
        cursor += consumed
        hold = active if swap else hold
        assert action.held == hold and action.consumed == consumed
        generated += attack
    assert not any(board)
    assert exit == (cursor, hold, bank, combo)
    assert credit == generated + payable(bank) - payable(point.bank)


def replay_point(book, point, rules):
    all_routes, exits, factual = exit_routes(book, point)
    for exit, credit, path in all_routes:
        verify(book, point, exit, credit, path, rules)
    actual, actual_credit, _ = factual
    assert exits[actual][0] >= actual_credit
    options = [
        dict(
            advance=cursor,
            hold=hold,
            bank=bank,
            combo=combo,
            credit=credit,
            keys=[action.keys for action in path],
            factual_context=exit == actual,
        )
        for exit, (credit, path) in exits.items()
        for cursor, hold, bank, combo in (exit,)
    ]
    return dict(
        seed=point.seed,
        depth=point.depth,
        lock=point.lock,
        node=point.node,
        visible=point.shown,
        draw=point.draw,
        remainder=point.remainder,
        input_hold=point.hold,
        input_bank=point.bank,
        input_combo=point.combo,
        factual_credit=actual_credit,
        factual_next_completed=point.next_completed,
        options=options,
        paths=len(all_routes),
    )


def grouping(rows):
    counts = Counter()
    for row in rows:
        options = row["options"]
        counts["contexts"] += 1
        counts["suffix_paths"] += row["paths"]
        counts["multiple_paths"] += row["paths"] > 1
        counts["multiple_exit_contexts"] += len(options) > 1
        counts["alternate_hold"] += len({r["hold"] for r in options}) > 1
        counts["alternate_advance"] += len({r["advance"] for r in options}) > 1
        counts["alternate_bank_combo"] += (
            len({(r["bank"], r["combo"]) for r in options}) > 1
        )
    return counts


def reveals(mask, length):
    if not length:
        yield (), mask
        return
    mask = mask or 127
    for piece in range(1, 8):
        bit = 1 << (piece - 1)
        if mask & bit:
            for tail, remaining in reveals(mask ^ bit, length - 1):
                yield (piece, *tail), remaining


def ask(planner, node, shown, rem, hold, bank, combo, args):
    action, evidence = planner.decide(
        node,
        shown,
        rem,
        hold,
        bank,
        combo,
        0,
        deadline=perf_counter() + args.query_ms / 1000,
        nodes=args.nodes,
    )
    if evidence["stopped"] is not None:
        raise RuntimeError(f"Boundary evidence unresolved: {evidence['stopped']}")
    return action, evidence


def expected_viability(planner, row, exit, args):
    start = tuple(row["visible"])[exit["advance"] :]
    worlds = []
    for tail, rem in reveals(row["remainder"], 6 - len(start)):
        _, evidence = ask(
            planner,
            planner.book.roots,
            start + tail,
            rem,
            exit["hold"],
            exit["bank"],
            exit["combo"],
            args,
        )
        worlds.append(evidence["completion_probability"])
    return dict(
        worlds=len(worlds),
        mean_completion=mean(worlds),
        min_completion=min(worlds),
        max_completion=max(worlds),
    )


def matched_follow(planner, row, exit, args):
    draw = row["draw"] + exit["advance"]
    tape = tuple(map(PIECES.index, seed_draws(row["seed"], draw + LOCKS + 8)))
    assert tape[row["draw"] : row["draw"] + 6] == tuple(row["visible"])
    rem = revealed(row["remainder"], tape[row["draw"] + 6 : draw + 6])
    hold, bank, combo = exit["hold"], exit["bank"], exit["combo"]
    node = planner.book.roots
    steps = []
    root_probability = None
    for lock in range(LOCKS):
        shown = tape[draw : draw + 6]
        action, evidence = ask(planner, node, shown, rem, hold, bank, combo, args)
        if root_probability is None:
            root_probability = evidence["completion_probability"]
        if action is None:
            break
        bank, combo, generated = score_lock(bank, combo, action.lines, action.base)
        steps.append(
            dict(
                lock=lock + 1,
                keys=action.keys,
                generated=generated,
                bank=bank,
                combo=combo,
                board=action.board,
                hold=action.held,
                visible=shown,
                rows=action.lines,
            )
        )
        node, hold = action.states, action.held
        rem = revealed(rem, tape[draw + 6 : draw + 6 + action.consumed])
        draw += action.consumed
    return dict(
        completed=planner.book.done(node),
        locks=len(steps),
        root_probability=root_probability,
        generated=sum(step["generated"] for step in steps),
        net_payable=payable(bank) - payable(exit["bank"]),
        steps=steps,
    )


def verify_matched_follow(environment, point, exit, book):
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=point.seed - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()

    def play(keys):
        inputs = np.full(15, 11, dtype=np.int64)
        inputs[: len(keys)] = keys
        return env._step(inputs)

    for keys in point.prior_keys:
        state = play(keys)
    shown, hold, bank, combo, pending, board = observed(state)
    depth, expected = book.nodes[point.node]
    assert depth == point.depth and not pending
    assert (shown, hold, bank, combo) == (
        point.shown,
        point.hold,
        point.bank,
        point.combo,
    )
    assert board == (0,) * (len(board) - len(expected)) + expected
    for keys in exit["keys"]:
        state = play(keys)
    shown, hold, bank, combo, pending, board = observed(state)
    assert not pending and not any(board)
    assert (hold, bank, combo) == (exit["hold"], exit["bank"], exit["combo"])
    count = len(exit["keys"])
    for step in exit["matched_next"]["steps"]:
        assert shown == step["visible"]
        state = play(step["keys"])
        shown, hold, bank, combo, pending, board = observed(state)
        assert (hold, bank, combo) == (step["hold"], step["bank"], step["combo"])
        assert not pending and not env._episode_ended
        assert board == (0,) * (len(board) - len(step["board"])) + step["board"]
        assert (int(state.reward["clear"]), int(state.reward["attack"])) == (
            step["rows"],
            step["generated"],
        )
        count += 1
    return count


def probe_next_cycle(cases, planner, args):
    counts = Counter()
    environment = core()
    for point, row in cases:
        options = row["options"]
        if len(options) < 2:
            continue
        for exit in options:
            exit["public_next"] = expected_viability(planner, row, exit, args)
        chosen = max(
            options,
            key=lambda e: (
                e["public_next"]["mean_completion"],
                e["credit"],
                e["factual_context"],
            ),
        )
        chosen["public_choice"] = True
        for exit in options:
            exit["matched_next"] = matched_follow(planner, row, exit, args)
            counts["core_replayed_counterfactual_locks"] += verify_matched_follow(
                environment, point, exit, planner.book
            )
            exit["combined_credit"] = (
                exit["credit"]
                + exit["matched_next"]["generated"]
                + exit["matched_next"]["net_payable"]
            )
        factual = next(exit for exit in options if exit["factual_context"])
        outcomes = [exit["matched_next"] for exit in options]
        yes = [result["completed"] for result in outcomes]
        counts.update(
            choice_contexts=1,
            actual_success_sensitive=any(yes) and not all(yes),
            actual_root_probability_sensitive=len(
                {r["root_probability"] for r in outcomes}
            )
            > 1,
            public_expectation_sensitive=len(
                {e["public_next"]["mean_completion"] for e in options}
            )
            > 1,
            known_best_completed=int(any(yes)),
            causal_changed=not chosen["factual_context"],
            factual_completed=factual["matched_next"]["completed"],
            causal_completed=chosen["matched_next"]["completed"],
            improved=chosen["matched_next"]["completed"]
            and not factual["matched_next"]["completed"],
            regressed=factual["matched_next"]["completed"]
            and not chosen["matched_next"]["completed"],
            factual_combined_credit=factual["combined_credit"],
            causal_combined_credit=chosen["combined_credit"],
        )
        print(
            row["seed"],
            row["lock"],
            len(options),
            factual["matched_next"]["completed"],
            chosen["matched_next"]["completed"],
            [o["public_next"]["worlds"] for o in options],
            flush=True,
        )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "overlay", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--query-ms", type=float, default=1800)
    parser.add_argument("--nodes", type=int, default=2_000_000)
    args = parser.parse_args()
    data = args.book.read_bytes()
    digest = sha256(data).hexdigest()
    book = MergedBook(json.loads(data))
    load_overlay(book, args.overlay, digest)
    rules = shapes_and_kicks()
    found = {}
    for source in args.reports:
        report = json.loads(source.read_text())
        assert report["hashes"]["book"] == digest
        assert (
            report["hashes"]["overlay"] == sha256(args.overlay.read_bytes()).hexdigest()
        )
        for point in points(report):
            key = (
                point.seed,
                point.depth,
                point.draw,
                point.node,
                point.hold,
                point.bank,
                point.combo,
                point.shown,
            )
            if key not in found:
                found[key] = point, replay_point(book, point, rules)
    rows = [row for _, row in found.values()]
    results = {
        depth: grouping([row for row in rows if row["depth"] == depth])
        for depth in (8, 9)
    }
    continuation = None
    if args.library is not None:
        library = load_library(args.library)
        with NativePublic(library, PackedBook(book), cache_bits=20) as planner:
            continuation = probe_next_cycle(found.values(), planner, args)
    assert "tensorflow" not in sys.modules
    payload = dict(
        summary=results,
        continuation=continuation,
        book_sha256=digest,
        overlay_sha256=sha256(args.overlay.read_bytes()).hexdigest(),
        source_sha256={
            p.name: sha256(p.read_bytes()).hexdigest() for p in args.reports
        },
        rows=rows,
    )
    with args.output.open("x") as output:
        json.dump(payload, output, indent=2)
    print(json.dumps(dict(summary=results, continuation=continuation), indent=2))


if __name__ == "__main__":
    main()
