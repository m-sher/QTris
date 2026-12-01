"""Find an exact five-lock empty exit after committing to a factual PC10 prefix."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_audit import PIECES, assert_live, seed_draws, shapes_and_kicks
from column_pc_repair import COLS, ColumnPC
from empty_pc5 import Book
from empty_pc5_check import audit_choice
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger, lock_keys, public_roots
from retro_retile_closure import digest

SHORT = 5
LONG = 10
DEPTHS = range(1, SHORT)
BOOK_REASONS = {"pc_book_cold", "pc_book_warm"}


def read(path):
    return json.loads(path.read_bytes())


def output(path, rows):
    with path.open("x") as f:
        json.dump(rows, f, separators=(",", ":"))
        f.write("\n")


def public(row):
    _, _, bank, combo, pieces, mask = row
    return (pieces[0], *pieces[2:]), mask, pieces[1], bank, combo


def solve(engine, board, position, horizon):
    visible, _, held, bank, combo = position
    answer = engine.solve(
        board,
        visible,
        held,
        bank,
        combo,
        locks=horizon,
        min_credit=None,
        max_nodes=10_000_000,
        deadline=perf_counter() + 2,
    )
    if answer.status not in ("optimal", "no_completion"):
        raise ValueError(f"Exact {horizon}-lock solve was incomplete: {answer.status}")
    steps = (
        [
            {
                "keys": s.keys,
                "board": s.board,
                "effect": [s.bank, s.combo, s.lines, s.attack, 0],
                "hold": s.hold,
            }
            for s in answer.plan.steps
        ]
        if answer.plan
        else []
    )
    return {"ms": answer.milliseconds, "nodes": answer.nodes, "steps": steps}


def replay(environment, seed, public_state, raw, steps, board, rules, *, preserve=True):
    visible, _, hold, bank, combo = public_state
    if tuple(raw[:6]) != tuple(visible):
        raise ValueError("Replay uses a different visible six")
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=seed - 1,
        idx=0,
        use_shaping=False,
    )
    env._reset()
    active = type(env._hold_piece)
    occupancy = np.asarray(board, dtype=np.uint16)[:, None] & COLS != 0
    env._board[:] = occupancy
    env._vis_board[:] = occupancy
    env._active_piece = env._spawn_piece(active(raw[0]))
    env._hold_piece = active(hold)
    env._queue = [active(p) for p in raw[1:6]]
    env._next_bag = [active(p) for p in raw[6:]]
    env._scorer._b2b, env._scorer._combo = bank, combo
    cursor = 0
    board = list(board)
    for event in steps:
        keys = lock_keys(event["keys"])
        used = 1 + int(keys[0] == 1 and not hold)
        placed_hold = hold or raw[cursor + 1] if keys[0] == 1 else hold
        step = {**event, "board": list(event["board"])}
        old_bank = bank
        board, bank, combo, hold = independent_step(
            board,
            raw[cursor],
            placed_hold,
            bank,
            combo,
            step,
            rules,
        )
        assert_live(board)
        cursor += used
        observed = env._step(
            np.array([*keys, *((11,) * (15 - len(keys)))], dtype=np.int64)
        )
        actual = [
            env._scorer._b2b,
            env._scorer._combo,
            int(observed.reward["clear"]),
            int(observed.reward["attack"]),
            int(env._episode_ended),
        ]
        next_pieces = [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
        if (
            actual != event["effect"]
            or ((env._board != 0) @ COLS).tolist() != board
            or observed.observation["pieces"].tolist() != next_pieces
            or event.get("hold", hold) != hold
            or (preserve and bank < old_bank)
        ):
            raise ValueError(
                "Production key playback disagrees with the public witness"
            )
    return len(steps)


def draw_positions(game, rules):
    row = list(public_roots(game, rules))
    raw = tuple(map(PIECES.index, seed_draws(game["seed"], game["locks"] + 20)))
    starts, cursor = [], 0
    for position, event in zip(row, game["trajectory"], strict=True):
        visible, _, hold, _, _ = public(position)
        if visible != raw[cursor : cursor + 6]:
            raise ValueError("Source pieces do not follow the seeded tape")
        starts.append(cursor)
        cursor += 1 + int(lock_keys(event["keys"])[0] == 1 and not hold)
    return row, raw, starts


def variant(forecast, mature, certified):
    mass = forecast.get("total_future_suffixes")
    credit = forecast.get("attempted_credit")
    locks = forecast.get("attempted_locks")
    rate = credit / locks if credit is not None and locks else None
    expectation = credit / mass if credit is not None and mass else None
    rank = None
    if certified is not None:
        if not mature:
            rank = "cold_gate"
        elif (
            not mass
            or credit is None
            or forecast.get("source") != "native"
            or forecast.get("stopped") is not None
            or forecast.get("partial")
        ):
            rank = "forecast_gate"
        elif certified * mass <= credit:
            rank = "total_credit_gate"
        else:
            rank = "would_pass_static_gate"
    return {
        "static_gate": rank,
        "forecast_credit": expectation,
        "forecast_rate": rate,
        "beats_forecast_rate": certified / SHORT > rate
        if certified is not None and rate is not None
        else None,
    }


def cycle(game, attempt, rows, raw, starts, repair, book, env, rules):
    index = attempt["start_lock"] - 1
    if (
        attempt["locks"] != LONG
        or any(rows[index][1])
        or any(game["trajectory"][index + LONG - 1]["board"])
    ):
        raise ValueError("Expected a successful empty-to-empty ten-lock plan")
    entry = public(rows[index])
    visible, _, held, bank, combo = entry
    factual = game["trajectory"][index : index + LONG]
    entry_result = solve(repair, rows[index][1], entry, SHORT)
    native_steps = entry_result["steps"]
    native_credit = ledger(native_steps, bank)["credit"] if native_steps else None
    choices = book.choices(visible, held, bank)
    book_credit = choices[0].credit if choices else None
    replayed = 0
    if native_steps:
        replayed += replay(
            env,
            game["seed"],
            entry,
            raw[starts[index] :],
            native_steps,
            (0,) * 40,
            rules,
        )
    if choices:
        audit_choice(choices[0], visible, held, bank, combo, rules)
        if native_credit is None or native_credit < book_credit:
            raise ValueError(
                "Exhaustive native entry fails an independently replayed book route"
            )
    actual = ledger(factual, bank)
    if actual["credit"] != attempt["net_credit"]:
        raise ValueError("Attempt record differs from factual credit")
    old_policy = variant(attempt["first_forecast"], attempt["mature"], book_credit)
    depths = []
    for depth in DEPTHS:
        current = rows[index + depth]
        pre_board, sub_public = current[1], public(current)
        if not any(pre_board):
            raise ValueError("Recorded PC10 is already empty within four placements")
        used = starts[index + depth] - starts[index]
        needed = SHORT - depth + int(not sub_public[2])
        if (
            used + needed != SHORT + int(not held)
            or sub_public[0][:needed] != visible[used : used + needed]
        ):
            raise ValueError("Interior PC5 uses a piece unseen at the original entry")
        proof = solve(repair, pre_board, sub_public, SHORT - depth)
        reason = factual[depth]["decision_reason"]
        row = {
            "depth": depth,
            "lock": index + depth + 1,
            "reason": reason,
            "book_active": reason in BOOK_REASONS,
            "proof": proof,
        }
        if proof["steps"]:
            whole = [*factual[:depth], *proof["steps"]]
            short = ledger(whole, bank)
            if (
                native_credit is None
                or short["credit"] > native_credit
                or native_credit < (book_credit or 0)
            ):
                raise ValueError("Interior PC5 escaped the exhaustive entry bound")
            replayed += replay(
                env, game["seed"], entry, raw[starts[index] :], whole, (0,) * 40, rules
            )
            remaining_baseline = ledger(factual[depth:SHORT], sub_public[3])
            remaining_short = ledger(proof["steps"], sub_public[3])
            row.update(
                {
                    "public": sub_public,
                    "board": pre_board,
                    "sunk_credit": ledger(factual[:depth], bank)["credit"],
                    "original_h5_suffix": remaining_baseline,
                    "new_h5_suffix": remaining_short,
                    "five_lock_credit": short["credit"],
                    "pace_beats_factual_pc10": LONG * short["credit"]
                    > SHORT * actual["credit"],
                    "stock_adjusted_h5_gain": remaining_short["credit"]
                    - remaining_baseline["credit"]
                    - 0.3 * remaining_baseline["ending_cells"],
                }
            )
        depths.append(row)
    return {
        "seed": game["seed"],
        "entry_lock": index + 1,
        "start": entry,
        "mature": attempt["mature"],
        "repair_completed": attempt["repair_completed"],
        "entry_native": entry_result,
        "native_credit": native_credit,
        "compiled_credit": book_credit,
        "source_forecast": attempt["first_forecast"],
        "legacy": old_policy,
        "factual_pc10": actual,
        "depths": depths,
        "replayed_locks": replayed,
    }


def observed_variant(path, book):
    data = read(path)
    counts = Counter()
    rows = []
    for game in data["pc5"]:
        trace = game["trajectory"]
        for forecast in game["book"]["queries"]:
            if not forecast["entering"]:
                continue
            i = forecast["lock"] - game["start_lock"]
            if i < 0 or i + SHORT > len(trace):
                continue
            counts["entry_queries"] += 1
            receipt = trace[i]
            if i and any(trace[i - 1]["board"]):
                raise ValueError("Earlier variant logged a nonempty entry")
            bank = trace[i - 1]["effect"][0] if i else game["start_bank"]
            if forecast["mature"] != (bank >= 4):
                raise ValueError("Earlier variant changed the maturity threshold")
            active, hold, *preview = receipt["pieces_before"]
            choices = book.choices((active, *preview), hold, bank)
            if not choices:
                continue
            counts["feasible"] += 1
            certified = receipt["decision_reason"] == "pc5_certified"
            rules = variant(forecast, forecast["mature"], choices[0].credit)
            outcome = ("accepted" if certified else "declined", rules["static_gate"])
            counts["/".join(outcome)] += 1
            if not certified and rules["beats_forecast_rate"]:
                counts["declined_higher_per_lock"] += 1
            rows.append(
                {
                    "seed": game["seed"],
                    "lock": forecast["lock"],
                    "credit": choices[0].credit,
                    "pc5_executed": certified,
                    "reason": receipt["decision_reason"],
                    **rules,
                }
            )
    return {
        "mode": data["mode"],
        "sha256": digest(path),
        "counts": counts,
        "rows": rows,
    }


def scan(args):
    verified = read(args.verified)["inputs"]
    if (
        digest(args.dev) != verified["actual"]
        or digest(args.rep) != verified["other_actual"]
    ):
        raise ValueError("Source is outside the independently verified matched16")
    repair = ColumnPC(args.repair)
    book = Book.load(args.pc5)
    rules, env = shapes_and_kicks(), core()
    groups = {}
    for panel in ("dev", "rep"):
        report = read(getattr(args, panel))
        if digest(args.repair) != report["repair_library_sha256"]:
            raise ValueError("Repair library differs from trace configuration")
        records = []
        for game in report["episodes"]:
            states, raw, starts = draw_positions(game, rules)
            for attempt in game["book"]["attempts"]:
                if not attempt["completed"]:
                    continue
                records.append(
                    cycle(game, attempt, states, raw, starts, repair, book, env, rules)
                )
        groups[panel] = {
            "cycles": records,
            "counts": dict(Counter(r["mature"] for r in records)),
        }
    if "tensorflow" in sys.modules:
        raise ValueError("CPU-only audit loaded TensorFlow")
    output(
        args.out,
        {
            "hashes": {
                name: digest(getattr(args, name))
                for name in ("dev", "rep", "verified", "repair", "pc5")
            },
            "panels": groups,
            "observed_legacy": [observed_variant(path, book) for path in args.legacy],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dev", "rep", "verified", "repair", "pc5", "out"):
        parser.add_argument(flag, type=Path)
    parser.add_argument("--legacy", nargs="+", default=(), type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report file")
    scan(args)


if __name__ == "__main__":
    main()
