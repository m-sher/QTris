"""Test five- and fifteen-lock empty returns after actual public PC10 abstentions."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from known_book_keycheck import core
from retro_book import LOCKS, payable, revealed, score_lock
from retro_boundary_value import ask, reveals, visible
from retro_close import load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook, board_key
from retro_public_chain import observed
from retro_reentry import candidates, load_rollout
from retro_warm import PackedBook, load_library


def unique_stops(reports):
    by_state = {}
    arms = Counter()
    for source in reports:
        for row in source["rows"]:
            case = row.get("paired_exact", row)
            if case["reason"] != "no_public_completion":
                continue
            stop = case["stop"]
            key = (
                case["seed"],
                stop["lock"],
                stop["node"],
                stop["hold"],
                stop["bank"],
                stop["combo"],
                tuple(stop["visible"]),
                stop["remainder"],
            )
            by_state.setdefault(key, case)
            arms[case["arm"]] += 1
    return list(by_state.values()), arms


def contexts(book, index, roller, stop):
    depth = stop["depth"]
    shown = tuple(stop["visible"])
    hold, bank, combo = stop["hold"], stop["bank"], stop["combo"]
    board = (0,) * (40 - len(stop["board"])) + tuple(stop["board"])
    assert book.nodes[stop["node"]] == (depth, board_key(board))
    options = {}

    def add(stage, board, bridge, post_hold, post_bank, post_combo, attack):
        for shift in (-5, 5):
            graph_depth = stage + shift
            if not 0 < graph_depth <= LOCKS:
                continue
            node = index.get((graph_depth, board))
            if node is None:
                continue
            used_hold = bridge is not None and bridge[0] == 1
            consumed = int(bridge is not None) + int(used_hold and not hold)
            option = dict(
                total_length=stage + LOCKS - graph_depth,
                graph_depth=graph_depth,
                graph_node=node,
                bridge=bridge,
                attack=attack,
                consumed=consumed,
                hold=post_hold,
                bank=post_bank,
                combo=post_combo,
            )
            key = node, consumed, post_hold, post_bank, post_combo, attack
            previous = options.get(key)
            if previous is None or (len(bridge or ()), bridge or ()) < (
                len(previous["bridge"] or ()),
                previous["bridge"] or (),
            ):
                options[key] = option

    add(depth, board_key(board), None, hold, bank, combo, 0)
    batch = roller.enumerate([board], [[shown[0], hold, *shown[1:]]], [bank], [combo])
    keep_count = 0
    for lock in candidates(batch, 0, bank):
        keep_count += 1
        add(
            depth + 1,
            lock.board,
            lock.keys,
            lock.hold,
            lock.bank,
            lock.combo,
            lock.attack,
        )
    return list(options.values()), keep_count


def measure_option(planner, stop, option, args):
    tail = tuple(stop["visible"])[option["consumed"] :]
    success = Fraction()
    paid = Fraction()
    worlds = 0
    if planner.book.done((option["graph_node"],)):
        return dict(
            completion_probability=1.0,
            probability_ratio=(1, 1),
            conditional_remaining_credit=0.0,
            new_previews_worlds=1,
        )
    for extra, mask in reveals(stop["remainder"], option["consumed"]):
        _, evidence = ask(
            planner,
            (option["graph_node"],),
            tail + extra,
            mask,
            option["hold"],
            option["bank"],
            option["combo"],
            args,
        )
        denominator = evidence["total_future_suffixes"]
        success += Fraction(evidence["completed_suffixes"], denominator)
        paid += Fraction(evidence["successful_credit"], denominator)
        worlds += 1
    probability = success / worlds
    return dict(
        completion_probability=float(probability),
        probability_ratio=(probability.numerator, probability.denominator),
        conditional_remaining_credit=float(paid / success) if success else None,
        new_previews_worlds=worlds,
    )


def verify_playback(environment, planner, case, option, args):
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=case["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()

    def play(keys):
        inputs = np.full(15, 11, dtype=np.int64)
        inputs[: len(keys)] = keys
        return env._step(inputs)

    for lock in case["steps"]:
        assert visible(state.observation["pieces"]) == tuple(visible(lock["pieces"]))
        state = play(lock["keys"])
        assert tuple(map(int, state.observation["pieces"])) == tuple(
            lock["pieces_after"]
        )
        assert not env._episode_ended
    stop, start = case["stop"], case["cycle_entry"]
    shown, hold, bank, combo, pending, board = observed(state)
    assert not pending
    assert (shown, hold, bank, combo, board) == (
        tuple(stop["visible"]),
        stop["hold"],
        stop["bank"],
        stop["combo"],
        tuple(stop["board"]),
    )
    mask = stop["remainder"]
    node = option["graph_node"]
    generated = case["generated"] - start["generated"]
    path = []

    def lock(keys, after_node, consumed, predicted, expected_hold):
        nonlocal state, mask, shown, hold, bank, combo, generated
        state = play(keys)
        after_shown, hold, bank, combo, pending, occupied = observed(state)
        rows, attack = int(state.reward["clear"]), int(state.reward["attack"])
        assert not pending and not env._episode_ended
        assert (bank, combo, attack) == predicted and hold == expected_hold
        assert shown[consumed:] == after_shown[:-consumed]
        expected = planner.book.nodes[after_node][1]
        assert board_key(occupied) == expected
        mask = revealed(mask, after_shown[-consumed:])
        shown = after_shown
        generated += attack
        path.append(
            dict(
                keys=keys,
                generated=attack,
                rows=rows,
                bank=bank,
                combo=combo,
                board=occupied,
                visible=shown,
                hold=hold,
            )
        )

    if option["bridge"] is not None:
        lock(
            option["bridge"],
            node,
            option["consumed"],
            (option["bank"], option["combo"], option["attack"]),
            option["hold"],
        )
    while not planner.book.done((node,)):
        action, _ = ask(planner, (node,), shown, mask, hold, bank, combo, args)
        if action is None:
            break
        predicted = score_lock(bank, combo, action.lines, action.base)
        assert predicted[0] >= bank
        node = action.states[0]
        lock(action.keys, node, action.consumed, predicted, action.held)
    complete = planner.book.done((node,))
    played = stop["depth"] + len(path)
    assert played <= option["total_length"] and (
        not complete or played == option["total_length"]
    )
    net = payable(bank) - payable(start["bank"])
    return dict(
        completed=complete,
        locks_in_cycle=played,
        generated=generated,
        net_payable=net,
        total_credit=generated + net,
        total_app=(generated + net) / played,
        path=path,
    )


def measure(cases, planner, roller, args):
    book = planner.book
    index = {node: i for i, node in enumerate(book.nodes)}
    collected = []
    totals, by_depth = Counter(), {}
    environment = None
    for case in cases:
        stop = case["stop"]
        options, keep_count = contexts(book, index, roller, stop)
        depth = stop["depth"]
        count = by_depth.setdefault(depth, Counter())
        row = dict(
            seed=case["seed"],
            arm=case["arm"],
            depth=depth,
            lock=stop["lock"],
            node=stop["node"],
            board=stop["board"],
            pieces=stop["visible"],
            hold=stop["hold"],
            bank=stop["bank"],
            combo=stop["combo"],
            public_remainder=stop["remainder"],
            keeps=keep_count,
            sunk_generated=case["generated"] - case["cycle_entry"]["generated"],
            sunk_locks=depth,
            sunk_payable=(payable(stop["bank"]) - payable(case["cycle_entry"]["bank"])),
            options=options,
        )
        direct = any(option["bridge"] is None for option in options)
        bridge = any(option["bridge"] is not None for option in options)
        count.update(
            cases=1,
            direct=direct,
            bridge=bridge,
            no_bridge=not bridge,
            no_match=not options,
            candidate_matches=len(options),
        )
        for option in options:
            option.update(measure_option(planner, stop, option, args))
        positive = [
            option for option in options if option["completion_probability"] > 0
        ]
        count["any_positive"] += bool(positive)
        if positive:

            def rank(option):
                gross = row["sunk_generated"] + row["sunk_payable"] + option["attack"]
                gross += payable(option["bank"]) - payable(stop["bank"])
                gross += option["conditional_remaining_credit"]
                return (
                    Fraction(*option["probability_ratio"]),
                    gross / option["total_length"],
                    option["bridge"] is None,
                )

            chosen = max(positive, key=rank)
            chosen["selected"] = True
            if environment is None:
                environment = core()
            row["follow"] = verify_playback(environment, planner, case, chosen, args)
            count["actual_recovery"] += row["follow"]["completed"]
        collected.append(row)
    for count in by_depth.values():
        totals.update(count)
    return dict(totals=totals, by_depth=by_depth, rows=collected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "overlay", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--query-ms", type=float, default=1800)
    parser.add_argument("--nodes", type=int, default=2_000_000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a fresh output path")
    start = perf_counter()
    data = args.book.read_bytes()
    digest = sha256(data).hexdigest()
    overlay = sha256(args.overlay.read_bytes()).hexdigest()
    book = MergedBook(json.loads(data))
    load_overlay(book, args.overlay, digest)
    documents = [json.loads(path.read_text()) for path in args.runs]
    assert all(
        doc["hashes"]["book"] == digest and doc["hashes"]["overlay"] == overlay
        for doc in documents
    )
    cases, original = unique_stops(documents)
    with NativePublic(
        load_library(args.library), PackedBook(book), cache_bits=19
    ) as planner:
        payload = measure(cases, planner, load_rollout(), args)
    assert "tensorflow" not in sys.modules
    payload.update(
        elapsed_seconds=perf_counter() - start,
        original_cases=original,
        hashes=dict(
            book=digest,
            overlay=overlay,
            library=sha256(args.library.read_bytes()).hexdigest(),
            sources={
                path.name: sha256(path.read_bytes()).hexdigest() for path in args.runs
            },
        ),
    )
    with args.output.open("x") as output:
        json.dump(payload, output, indent=2)
    print(
        json.dumps(
            {key: payload[key] for key in ("original_cases", "totals", "by_depth")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
