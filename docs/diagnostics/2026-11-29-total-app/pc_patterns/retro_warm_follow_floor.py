"""Test a certified lower floor only inside an already admitted warm PC10."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import assert_live, shapes_and_kicks
from column_pc_repair import ColumnPC
from empty_pc5_restart import Continuation, certificate, short_attempt
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger, lock_keys
from pc10_early_pc5 import draw_positions, output, public, read, replay
from retro_book import payable, revealed
from retro_boundary_hold_summary import estimate
from retro_boundary_hold_value import exact, fallback, raw_tail, step_book
from retro_cold import NativePublic
from retro_merge import board_key
from retro_reentry import load_rollout
from retro_retile_closure import digest, load
from retro_warm import PackedBook, load_library

FLOORS = (10, 11, 9, 0)
ENDPOINTS = (10, 20, 40)
TAILS = 8


def measure(planner, source, rules):
    nodes = {key: index for index, key in enumerate(planner.book.nodes)}
    counts = Counter()
    risks = []
    for game in source["episodes"]:
        states, _, _ = draw_positions(game, rules)
        trajectory = game["trajectory"]
        plans = iter(game["book"]["attempts"])
        upcoming = next(plans, None)
        attempt = None
        for archived in game["book"]["queries"]:
            lock = archived["lock"]
            i = lock - 1
            while upcoming and upcoming["start_lock"] <= lock:
                attempt, upcoming = upcoming, next(plans, None)
            if not archived["mature"]:
                continue
            total = archived["total_future_suffixes"]
            hits, finishes = archived["target_suffixes"], archived["completed_suffixes"]
            if archived["entering"]:
                counts["entering"] += 1
                counts["entering_no_target"] += not hits
                counts["entering_partial"] += bool(archived.get("partial"))
                continue
            if archived.get("stopped") or archived.get("partial"):
                raise ValueError("Expected exact archived active decisions")
            event = trajectory[i]
            counts["active"] += 1
            if not hits:
                counts["active_no_target"] += 1
                counts["active_no_target_with_completion"] += bool(finishes)
                counts["active_subtarget_followed"] += bool(finishes) and (
                    event["decision_reason"] == "pc_book_warm"
                )
            if not finishes:
                counts["active_no_completion"] += 1
                counts[f"no_completion_{event['decision_reason']}"] += 1
                continue
            if finishes == total:
                counts["active_full_completion"] += 1
                continue
            counts["active_risky"] += 1
            if event["decision_reason"] != "pc_book_warm":
                counts["active_risky_not_played"] += 1
                continue
            start = attempt["start_lock"] - 1
            depth = i - start
            board = [int(row) for row in states[i][1]]
            position = public(states[i])
            bank, combo = position[-2:]
            sunk = sum(e["effect"][3] for e in trajectory[start:i])
            sunk += payable(bank) - payable(attempt["start_bank"])
            if not 1 <= depth < 10 or archived["target"] != 12:
                raise ValueError(f"Not an active warm PC10: {game['seed']}, {lock}")
            node = nodes[depth, board_key(board)]
            started = perf_counter()
            current, stats = exact(planner, node, position, 12 - sunk)
            current_move = step_book(current, bank, combo)
            if not (
                stats["completed_suffixes"] == finishes
                and stats["target_suffixes"] == hits
                and stats["total_future_suffixes"] == total
                and current_move["board"] == event["board"]
                and current_move["hold"] == event["pieces_after"][1]
                and current_move["effect"] == event["effect"]
                and lock_keys(current_move["keys"]) == lock_keys(event["keys"])
            ):
                raise ValueError(
                    (
                        game["seed"],
                        lock,
                        "exact reference chooses a different physical move",
                    )
                )
            counts["risky_reference_parity"] += 1
            variants = {}
            for floor in FLOORS:
                action, result = exact(planner, node, position, floor - sunk)
                move = step_book(action, bank, combo)
                distinct = any(
                    move[k] != current_move[k] for k in ("board", "hold", "effect")
                )
                qualified = distinct and result["target_suffixes"] == total
                counts[f"floor_{floor}_different"] += distinct
                counts[f"floor_{floor}_all_worlds"] += qualified
                variants[str(floor)] = dict(
                    keys=list(lock_keys(move["keys"])),
                    distinct=distinct,
                    qualified=qualified,
                    **{
                        k: result[k]
                        for k in (
                            "target_suffixes",
                            "completed_suffixes",
                            "successful_credit",
                        )
                    },
                )
            risks.append(
                dict(
                    seed=game["seed"],
                    lock=lock,
                    start_lock=start + 1,
                    depth=depth,
                    board=board,
                    public=position,
                    sunk=sunk,
                    total=total,
                    hits=hits,
                    finishes=finishes,
                    keys=list(lock_keys(event["keys"])),
                    milliseconds=(perf_counter() - started) * 1000,
                    variants=variants,
                )
            )
    return dict(counts=dict(counts), risky=risks)


def ending(steps, start_bank):
    result = ledger(steps, start_bank)
    return dict(
        **result,
        pcs=sum(not any(step["board"]) for step in steps),
        adjusted=result["credit"] + 0.3 * result["ending_cells"],
    )


def follow(continuation, root, raw, target):
    _, mask, hold, bank, combo = root["public"]
    start_bank = bank
    board, depth, earned = root["board"], root["depth"], root["sunk"]
    node = continuation.nodes[depth, board_key(board)]
    route, steps, ends = [], [], {}
    initial_floor = target
    cycle_exit = None
    for i in range(ENDPOINTS[-1]):
        visible = raw[i : i + 6]
        pos = visible, mask, hold, bank, combo
        entering = not route and not any(board) and ENDPOINTS[-1] - i >= 10
        if entering:
            node, depth, earned = continuation.planner.book.roots[0], 0, 0
            target = 12 if bank >= 4 else 0
        action = None
        if node is not None:
            action, (hits, finishes) = continuation.query(node, pos, target - earned)
            if finishes and (not entering or hits):
                node, depth = action.states[0], depth + 1
            else:
                if cycle_exit is None:
                    cycle_exit = dict(kind="handoff", locks=i, earned=earned)
                action, node = None, None
                if depth == 4:
                    route = certificate(
                        short_attempt(
                            continuation.repair,
                            board,
                            pos,
                            6,
                            0,
                            perf_counter() + 0.008,
                        )
                    )
        if action is not None:
            move = step_book(action, bank, combo)
        else:
            if not route:
                route = list(continuation.finish(board, pos, ENDPOINTS[-1] - i))
            move = (
                route.pop(0)
                if route
                else fallback(continuation.engine, board, visible, hold, bank, combo)
            )
        if move is None:
            break
        previous = bank
        move = {**move, "board": list(move["board"])}
        board, bank, combo, hold = independent_step(
            board, visible[0], hold, bank, combo, move, continuation.rules
        )
        assert_live(board)
        if hold != move["hold"] or bank < previous:
            raise ValueError("Public continuation changes hold or breaks B2B")
        steps.append(move)
        earned += move["effect"][3] + payable(bank) - payable(previous)
        if not any(board):
            node = None
            if cycle_exit is None:
                cycle_exit = dict(kind="pc", locks=i + 1, earned=earned)
        elif node is not None and depth == 10:
            raise ValueError("Typed path ended nonempty")
        if i + 1 in ENDPOINTS:
            ends[i + 1] = ending(steps, start_bank)
        mask = revealed(mask, raw[i + 6 : i + 7])
    if initial_floor == FLOORS[0] and (
        cycle_exit is None
        or cycle_exit["kind"] != "pc"
        or cycle_exit["locks"] != 10 - root["depth"]
        or cycle_exit["earned"] < initial_floor
    ):
        raise ValueError("Certified branch failed to complete and pay its floor")
    return dict(cycle_exit=cycle_exit, ends=ends, steps=steps)


def experiment(planner, source, repair, risks, rules):
    engine, environment = load_rollout(), core()
    continuation = Continuation(planner, engine, rules, repair)
    games = {game["seed"]: game for game in source["episodes"]}
    draws = {seed: draw_positions(game, rules)[1:] for seed, game in games.items()}
    selected, receipt = set(), []
    verified = 0
    for root in risks:
        if not root["variants"][str(FLOORS[0])]["qualified"]:
            continue
        seed, index = root["seed"], root["lock"] - 1
        key = seed, root["start_lock"]
        if key in selected:
            continue
        selected.add(key)
        tape, starts = draws[seed]
        trajectory = games[seed]["trajectory"]
        raw = tape[starts[index] : starts[index] + ENDPOINTS[-1] + 8]
        if len(raw) < ENDPOINTS[-1] + 6 or len(trajectory) < index + ENDPOINTS[-1]:
            raise ValueError("Missing factual continuation through fixed endpoint")
        factual = trajectory[index : index + ENDPOINTS[-1]]
        verified += replay(
            environment, seed, root["public"], raw, factual, root["board"], rules
        )
        trials = []
        for trial in range(-1, TAILS):
            tail = (
                raw
                if trial == -1
                else raw_tail(root, trial, ENDPOINTS[-1] + 8, "warm-follow-floor-v1")
            )
            arms = {
                name: follow(continuation, root, tail, target)
                for name, target in (("target12", 12), ("floor10", FLOORS[0]))
            }
            for name, arm in arms.items():
                expected = (
                    root["keys"]
                    if name == "target12"
                    else root["variants"][str(FLOORS[0])]["keys"]
                )
                if tuple(expected) != lock_keys(arm["steps"][0]["keys"]):
                    raise ValueError("Rollout chose a different public first sequence")
                verified += replay(
                    environment,
                    seed,
                    root["public"],
                    tail,
                    arm["steps"],
                    root["board"],
                    rules,
                )
            trials.append(dict(trial=trial, raw=tail, **arms))
        receipt.append(
            dict(
                seed=seed,
                lock=root["lock"],
                trials=trials,
                factual={i: ending(factual[:i], root["public"][3]) for i in ENDPOINTS},
            )
        )
    return receipt, verified


def summarize(forks):
    results = {}
    for panel, actual in (("factual_draw_order", True), ("unseen_tails", False)):
        results[panel] = rows = {}
        for h in ENDPOINTS:
            complete = [
                (
                    root["seed"],
                    trial["target12"]["ends"][h],
                    trial["floor10"]["ends"][h],
                )
                for root in forks
                for trial in root["trials"]
                if (trial["trial"] == -1) == actual
                and h in trial["target12"]["ends"]
                and h in trial["floor10"]["ends"]
            ]
            outcomes = defaultdict(list)
            for seed, control, treated in complete:
                outcomes[seed].append([treated["adjusted"] - control["adjusted"]])
            rows[h] = dict(
                paired=len(complete),
                sum_delta={
                    metric: sum(
                        treated[metric] - control[metric]
                        for _, control, treated in complete
                    )
                    for metric in (
                        "generated",
                        "net_bank",
                        "credit",
                        "ending_cells",
                        "adjusted",
                        "pcs",
                        "rows",
                    )
                },
                stock_adjusted_uncertainty=estimate(outcomes) if outcomes else None,
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "verified",
        "book",
        "closure",
        "overlay",
        "library",
        "repair",
        "out",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    hashes = {
        name: digest(getattr(args, name))
        for name in (
            "source",
            "verified",
            "book",
            "closure",
            "overlay",
            "library",
            "repair",
        )
    }
    source = read(args.source)
    if hashes["source"] not in {r["sha256"] for r in read(args.verified)["reports"]}:
        raise ValueError("Source does not match the independent key audit")
    if (
        source["cap"] != 512
        or len(source["seeds"]) != 8
        or source.get("pressure")
        or source["control_episodes"]
    ):
        raise ValueError("Expected the eight fixed long zero-garbage traces")
    for name, key in (
        ("book", "book_sha256"),
        ("closure", "overlay_sha256"),
        ("overlay", "boundary_overlay_sha256"),
        ("repair", "repair_library_sha256"),
    ):
        if hashes[name] != source[key]:
            raise ValueError(f"{name} does not match the original controller")
    packed = PackedBook(load(args.book, args.closure, args.overlay))
    rules = shapes_and_kicks()
    with NativePublic(load_library(args.library), packed, 20) as planner:
        report = measure(planner, source, rules)
        print(report["counts"], flush=True)
        forks, verified = experiment(
            planner, source, ColumnPC(args.repair), report["risky"], rules
        )
    if "tensorflow" in sys.modules:
        raise ValueError("CPU-only audit loaded TensorFlow")
    output(
        args.out,
        dict(
            hashes=hashes,
            floors=FLOORS,
            endpoints=ENDPOINTS,
            tails=TAILS,
            forks=forks,
            verified=verified,
            paired=summarize(forks),
            **report,
        ),
    )


if __name__ == "__main__":
    main()
