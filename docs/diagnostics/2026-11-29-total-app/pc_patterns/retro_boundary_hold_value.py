"""Measure held-piece interventions at the same observed mature empty seam."""

import argparse
from collections import defaultdict
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from chain_audit import PIECES, assert_live, seed_draws, shapes_and_kicks
from column_pc_repair import COLS
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger, lock_keys, public_roots
from retro_book import payable, revealed, score_lock
from retro_boundary_retile import digest
from retro_cold import NativePublic
from retro_reentry import load_rollout
from retro_retile_closure import load
from retro_warm import PackedBook, load_library

PER_SEED = 6
TAILS = 3
FIT_TAILS = 4
FIT_CAP = 20
CAP = 40
TARGET = 12
ENDPOINTS = (10, 20, 40)
BASELINE_RATE = 1.2


class ExitHolds:
    def __init__(self, packed, path):
        lib = ctypes.CDLL(str(path.resolve()))
        self.solve = lib.exit_holds
        ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        cardinal = ctypes.c_int
        self.solve.argtypes = [
            cardinal,
            cardinal,
            ints,
            ints,
            ints,
            np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
            ints,
            cardinal,
            cardinal,
            cardinal,
            cardinal,
            ints,
            ints,
            ints,
        ]
        self.solve.restype = cardinal
        self.packed = packed
        self.root = packed.book.roots[0]
        self.end = packed.book.nodes.index((10, ()))

    def holds(self, root):
        raw = np.asarray(root["preceding_raw"], dtype=np.int32)
        _, _, held, bank, combo = root["preceding_public"]
        _, _, _, after_bank, after_combo = root["public"]
        exact, loose, routes = (
            np.empty(8, dtype=np.int32),
            np.empty(8, dtype=np.int32),
            np.empty((8, 10), dtype=np.int32),
        )
        count = self.solve(
            self.root,
            self.end,
            *self.packed.arrays[2:],
            raw,
            held,
            combo,
            after_bank - bank,
            after_combo,
            exact,
            loose,
            routes,
        )
        if count < 0:
            raise ValueError("Invalid ordered crossing into the observed seam")
        return exact, loose, routes, count


def ordinal(*values):
    return sha256(json.dumps(values).encode()).digest()


def contexts(source, rules):
    rows = []
    by_seed = defaultdict(int)
    for game in source["episodes"]:
        previous = None
        roots = []
        for i, board, bank, combo, pieces, mask in public_roots(game, rules):
            if any(board):
                continue
            visible = (pieces[0], *pieces[2:])
            primary = [visible, mask, pieces[1], bank, combo]
            if (
                previous
                and i - previous[0] == 10
                and i + CAP <= game["locks"]
                and previous[1][2]
                and previous[1][3] >= 4
                and pieces[1]
            ):
                start, initial = previous
                events = game["trajectory"][start:i]
                raw = tuple(event["pieces_before"][0] for event in events)
                if raw[:6] != initial[0]:
                    raise ValueError("Preceding cycle differs from initial visibility")
                observed = game["trajectory"][i - 1]["pieces_after"]
                if observed != list(pieces):
                    raise ValueError(
                        "Trace does not have the same raw cursor at the seam"
                    )
                roots.append(
                    {
                        "seed": game["seed"],
                        "lock": i + 1,
                        "public": primary,
                        "preceding_lock": start + 1,
                        "preceding_public": initial,
                        "preceding_raw": raw,
                        "preceding_ledger": ledger(events, initial[3]),
                    }
                )
            previous = (i, primary)
        by_seed[game["seed"]] = len(roots)
        roots.sort(key=lambda r: ordinal("boundary-hold-v1", game["seed"], r["lock"]))
        rows.extend(roots[:PER_SEED])
    if len(rows) < 40:
        raise ValueError("Expected at least forty prospective empty boundary contexts")
    return rows, dict(by_seed)


def reproduce_path(packed, root, held, attack, path, rules):
    _, _, hold, bank, combo = root["preceding_public"]
    initial_bank = bank
    board = [0] * 40
    rows = []
    for active, edge in zip(root["preceding_raw"], path, strict=True):
        option = packed.action(int(edge), active, hold)
        if option.consumed != 1:
            raise ValueError("Occupied-hold proof changed the raw cursor")
        post_bank, post_combo, generated = score_lock(
            bank, combo, option.lines, option.base
        )
        row = {
            "keys": option.keys,
            "board": [0] * (40 - len(option.board)) + list(option.board),
            "effect": [post_bank, post_combo, option.lines, generated, 0],
            "hold": option.held,
        }
        board, bank, combo, hold = independent_step(
            board, active, hold, bank, combo, row, rules
        )
        assert_live(board)
        rows.append(row)
    quality = ledger(rows, initial_bank)
    if (
        any(board)
        or hold != held
        or [bank, combo] != root["public"][3:]
        or quality["generated"] != attack
    ):
        raise ValueError("Physically reachable hold witness fails its endpoint")
    return {"credit": quality["credit"], "generated": attack, "steps": rows}


def exact(planner, node, public, target=TARGET):
    action, stat = planner.decide(
        (node,), *public, target, nodes=20_000_000, deadline=perf_counter() + 10
    )
    if stat["stopped"] is not None:
        raise RuntimeError(
            f"Exact public state exceeded offline limit: {stat['stopped']}"
        )
    return action, stat


def measure(planner, root, witness, rules):
    visible, mask, actual_hold, bank, combo = root["public"]
    attack, possible, paths, nodes = witness.holds(root)
    holds = {}
    for held in range(1, 8):
        _, stat = exact(
            planner, planner.book.roots[0], [visible, mask, held, bank, combo]
        )
        feasible = int(attack[held])
        physical = (
            reproduce_path(planner.packed, root, held, feasible, paths[held], rules)
            if feasible >= 0
            else None
        )
        holds[str(held)] = {
            "status": (
                "observed"
                if held == actual_hold
                else "same_counters"
                if physical
                else "different_counters"
                if possible[held] >= 0
                else "synthetic"
            ),
            "prior_witness": physical,
            "prior_any_counters_credit": int(possible[held])
            if possible[held] >= 0
            else None,
            **{
                key: stat[key]
                for key in (
                    "target_suffixes",
                    "completed_suffixes",
                    "total_future_suffixes",
                    "successful_credit",
                    "attempted_credit",
                    "attempted_locks",
                    "milliseconds",
                )
            },
        }
    if len({r["total_future_suffixes"] for r in holds.values()}) != 1:
        raise ValueError("Held piece altered the posterior")
    observed = holds[str(actual_hold)]
    factual_credit = root["preceding_ledger"]["credit"]
    reference = (observed["prior_witness"] or {}).get("credit", factual_credit)

    def rank(held, prior=False):
        row = holds[str(held)]
        forecast = (
            row["attempted_credit"] - BASELINE_RATE * row["attempted_locks"]
        ) / row["total_future_suffixes"]
        prior_cost = (row["prior_witness"] or {}).get(
            "credit", factual_credit
        ) - reference
        return (
            forecast + (prior_cost if prior else 0),
            row["target_suffixes"],
            held == actual_hold,
            -held,
        )

    comparable = [
        int(h) for h, v in holds.items() if v["status"] in ("observed", "same_counters")
    ]
    arbitrary = [
        int(h)
        for h, v in holds.items()
        if not v["prior_witness"] and int(h) != actual_hold
    ]
    own = max(comparable, key=lambda h: rank(h, True))
    synthetic = max(arbitrary, key=rank) if arbitrary else actual_hold
    return {
        **root,
        "holds": holds,
        "ordered_nodes": nodes,
        "chosen_physical": own,
        "selected_counter_matched_reference_credit": reference,
        "chosen_synthetic": synthetic,
    }


def raw_tail(root, trial, extension, domain="boundary-hold-tail-v1"):
    visible, mask, _, _, _ = root["public"]
    rng = Random(str((domain, root["seed"], root["lock"], trial)))
    draws = list(visible)
    pending = [p for p in range(1, 8) if mask & (1 << (p - 1))]
    rng.shuffle(pending)
    draws += pending
    while len(draws) < extension:
        bag = list(range(1, 8))
        rng.shuffle(bag)
        draws += bag
    revealed(mask, draws[6:])
    return tuple(draws)


def fallback(engine, board, visible, hold, bank, combo):
    obs = visible[0], hold, *visible[1:]
    batch = engine.enumerate([board], [obs], [bank], [combo])
    candidates = []
    for i in range(batch.offsets[0], batch.offsets[1]):
        b, c, lines, attack, dead = map(int, batch.effects[i])
        if dead or b < bank:
            continue
        keys = lock_keys(batch.keys[i].tolist())
        rank = float(batch.board_cost[i]) - 3.0 * attack - 0.6 * max(c, 0)
        next_hold = int(batch.next_pieces[i][1])
        candidates.append((rank, len(keys), keys, i, next_hold))
    if not candidates:
        return None
    _, _, keys, i, next_hold = min(candidates)
    return {
        "board": batch.boards[i].tolist(),
        "keys": keys,
        "effect": batch.effects[i].tolist(),
        "hold": next_hold,
        "book": False,
    }


def step_book(action, bank, combo):
    b, c, attack = score_lock(bank, combo, action.lines, action.base)
    return {
        "board": [0] * (40 - len(action.board)) + list(action.board),
        "keys": action.keys,
        "effect": [b, c, action.lines, attack, 0],
        "hold": action.held,
        "book": True,
    }


def continue_public(planner, engine, rules, root, raw, held, cache, cap=CAP):
    _, mask, _, bank, combo = root["public"]
    start_bank = bank
    board, node, remaining, sunk = [0] * 40, None, 0, 0
    trail = []
    pcs = 0
    for cursor in range(cap):
        visible = raw[cursor : cursor + 6]
        if not any(board) and node is None and cursor <= cap - 10:
            node, remaining, sunk = planner.book.roots[0], 10, 0
        action = None
        if node is not None:
            target = max(0, TARGET - sunk)
            public = visible, mask, held, bank, combo
            key = (node, public, target)
            if key not in cache:
                proposed, stat = exact(planner, node, public, target)
                cache[key] = proposed if stat["target_suffixes"] else None
            action = cache[key]
        if action is None:
            node = None
            move = fallback(engine, board, visible, held, bank, combo)
        else:
            move = step_book(action, bank, combo)
            node = action.states[0]
            remaining -= 1
        if move is None:
            break
        before = bank
        board, bank, combo, new_hold = independent_step(
            board, visible[0], held, bank, combo, move, rules
        )
        if move["hold"] != new_hold or bank < before:
            raise ValueError("Continuation keys change hold or break the bank")
        assert_live(board)
        held = new_hold
        pcs += int(not any(board))
        move["pcs"] = pcs
        sunk += move["effect"][3] + payable(bank) - payable(before)
        if action is not None and not remaining:
            if any(board):
                raise ValueError("Typed cycle ends nonempty")
            node = None
        trail.append(move)
        mask = revealed(mask, raw[cursor + 6 : cursor + 7])
    return {
        "locks": len(trail),
        "steps": trail,
        "ends": {
            h: {**ledger(trail[:h], start_bank), "pcs": trail[h - 1]["pcs"]}
            for h in ENDPOINTS
            if len(trail) >= h
        },
    }


def production(environment, root, raw, held, steps, prior=False):
    initial = root["preceding_public"] if prior else root["public"]
    visible, _, _, bank, combo = initial
    if tuple(visible) != tuple(raw[:6]):
        raise ValueError("Engine replay preview differs from the proven public input")
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=root["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    env._reset()
    piece = type(env._hold_piece)
    env._active_piece = env._spawn_piece(piece(raw[0]))
    env._hold_piece = piece(held)
    env._queue = [piece(x) for x in raw[1:6]]
    env._next_bag = [piece(x) for x in raw[6:]]
    env._scorer._b2b, env._scorer._combo = bank, combo
    for i, row in enumerate(steps):
        keys = row["keys"]
        outcome = env._step(
            np.array([*keys, *((11,) * (15 - len(keys)))], dtype=np.int64)
        )
        effects = [
            env._scorer._b2b,
            env._scorer._combo,
            int(outcome.reward["clear"]),
            int(outcome.reward["attack"]),
            int(env._episode_ended),
        ]
        before_queue = outcome.observation["pieces"].tolist()
        expected_queue = [raw[i + 1], row["hold"], *raw[i + 2 : i + 7]]
        if (
            effects != row["effect"]
            or ((env._board != 0) @ COLS).tolist() != row["board"]
            or before_queue != expected_queue
        ):
            raise ValueError(
                "Production key playback differs from controlled continuation"
            )
    return len(steps)


def prepare(args):
    source = json.loads(args.source.read_bytes())
    rules = shapes_and_kicks()
    roots, census = contexts(source, rules)
    graph = load(args.book, args.closure, args.overlay)
    packed = PackedBook(graph)
    witness = ExitHolds(packed, args.exit_library)
    inputs = ("source", "book", "closure", "overlay", "library", "exit_library")
    rows = []
    with NativePublic(load_library(args.library), packed, 20) as planner:
        for root in roots:
            rows.append(measure(planner, root, witness, rules))
            if len(rows) % 8 == 0:
                print("forecasts", len(rows), "/", len(roots), flush=True)
    out = {
        "hashes": {name: digest(getattr(args, name)) for name in inputs},
        "eligible": census,
        "sampled": len(rows),
        "rows": rows,
        "preregistered_tails": TAILS,
        "preregistered_cap": CAP,
    }
    with args.out.open("x") as file:
        json.dump(out, file, separators=(",", ":"))
        file.write("\n")


def preceding_credit(root, held):
    row = root["holds"][str(held)]["prior_witness"]
    return row["credit"] if row else root["preceding_ledger"]["credit"]


def estimate_two_cycles(planner, engine, rules, environment, root, cache):
    observed = root["public"][2]
    choices = [
        int(held)
        for held, row in root["holds"].items()
        if row["status"] in ("observed", "same_counters")
    ]
    if len(choices) == 1:
        return observed, {}, 0
    values = {}
    verified = 0
    for held in choices:
        credit = []
        for trial in range(10, 10 + FIT_TAILS):
            raw = raw_tail(root, trial, FIT_CAP + 8)
            played = continue_public(
                planner, engine, rules, root, raw, held, cache, cap=FIT_CAP
            )
            verified += production(environment, root, raw, held, played["steps"])
            end = played["ends"].get(FIT_CAP)
            credit.append(end["credit"] + 0.3 * end["ending_cells"] if end else None)
        values[held] = credit
    if any(x is None for x in values[observed]):
        return observed, values, verified
    candidates = (
        held for held, scores in values.items() if all(x is not None for x in scores)
    )
    winner = max(
        candidates,
        key=lambda held: (
            sum(values[held]) / FIT_TAILS + preceding_credit(root, held),
            held == observed,
            -held,
        ),
    )
    return winner, values, verified


def evaluate(args):
    data = json.loads(args.forecasts.read_bytes())
    if any(
        digest(getattr(args, k)) != data["hashes"][k]
        for k in ("book", "closure", "overlay", "library")
    ):
        raise ValueError("Continuation does not use the calibrated public graph")
    graph = load(args.book, args.closure, args.overlay)
    packed = PackedBook(graph)
    engine, rules, environment = load_rollout(), shapes_and_kicks(), core()
    rows = []
    checked = rejects = 0
    fit_checked = 0
    cache = {}
    with NativePublic(load_library(args.library), packed, 20) as planner:
        for root in data["rows"]:
            actual = root["public"][2]
            longer, fitted, checked_fit_root = estimate_two_cycles(
                planner, engine, rules, environment, root, cache
            )
            fit_checked += checked_fit_root
            held_by_arm = {
                "observed": actual,
                "reachable": root["chosen_physical"],
                "two_cycle": longer,
                "synthetic": root["chosen_synthetic"],
            }
            for held, info in root["holds"].items():
                witness = info["prior_witness"]
                if witness is None:
                    continue
                old_raw = tuple(
                    PIECES.index(p) for p in seed_draws(root["seed"], root["lock"] + 16)
                )
                begin = next(
                    i
                    for i in (root["preceding_lock"] - 1, root["preceding_lock"])
                    if tuple(old_raw[i : i + 10]) == tuple(root["preceding_raw"])
                    and revealed(0, old_raw[: i + 6]) == root["preceding_public"][1]
                )
                checked += production(
                    environment,
                    root,
                    old_raw[begin:],
                    root["preceding_public"][2],
                    witness["steps"],
                    True,
                )
            pair_rows = []
            for trial in range(TAILS):
                raw = raw_tail(root, trial, CAP + 8)
                arms = {}
                for hold in sorted(set(held_by_arm.values())):
                    ret = continue_public(
                        planner, engine, rules, root, raw, hold, cache
                    )
                    checked += production(environment, root, raw, hold, ret["steps"])
                    rejects += int(ret["locks"] < CAP)
                    arms[str(hold)] = ret
                pair_rows.append({"trial": trial, "common_tail": raw, "by_hold": arms})
            rows.append(
                {
                    "seed": root["seed"],
                    "lock": root["lock"],
                    "held_by_arm": held_by_arm,
                    "two_cycle_fit_tails": fitted,
                    "trials": pair_rows,
                }
            )
            if len(rows) % 4 == 0:
                print(
                    "paired rollouts",
                    len(rows),
                    "/",
                    len(data["rows"]),
                    checked,
                    flush=True,
                )
    report = {
        "forecast_sha256": digest(args.forecasts),
        "verification_locks": checked,
        "fit_verification_locks": fit_checked,
        "censored_branches": rejects,
        "rows": rows,
    }
    with args.out.open("x") as file:
        json.dump(report, file, separators=(",", ":"))
        file.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    forecast = sub.add_parser("prepare")
    for arg in (
        "source",
        "book",
        "closure",
        "overlay",
        "library",
        "exit_library",
        "out",
    ):
        forecast.add_argument(arg, type=Path)
    forecast.set_defaults(run=prepare)
    play = sub.add_parser("rollout")
    for arg in ("book", "closure", "overlay", "library", "forecasts", "out"):
        play.add_argument(arg, type=Path)
    play.set_defaults(run=evaluate)
    a = p.parse_args()
    if a.out.exists():
        p.error("Expected a fresh report file")
    a.run(a)


if __name__ == "__main__":
    main()
