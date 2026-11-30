"""Replay uniform pressure traces and independently check queue and key effects."""

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

import numpy as np

from chain_audit import FULL, HEIGHT, PIECES, landing, payable, score, seed_draws
from chain_audit import shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import digest, lock_keys
from retro_reentry import load_rollout


COLS = 1 << np.arange(10, dtype=np.uint16)
PC_REASONS = {
    "pc_book_cold",
    "pc_book_warm",
    "pc_repair",
    "pc_book_salvage",
    "public_pc_finish",
}


def pressure_events(seed, cap, chance):
    rng = Random(f"qtris-pressure-v1/{seed}")
    for _ in range(cap):
        rows = rng.randint(1, 4) if rng.random() < chance else 0
        yield rows, rng.randrange(10)


def pressure_environment():
    class Replay(core()):
        def __init__(self, seed, events):
            self.events = events
            super().__init__(
                queue_size=5,
                max_holes=50,
                max_steps=None,
                max_len=15,
                pathfinding=False,
                seed=seed - 1,
                idx=0,
                use_shaping=False,
                garbage_push_delay=1,
            )

        def _add_to_garbage_queue(self):
            rows, hole = self.events[self._step_num - 1]
            if rows:
                self._garbage_queue.append((rows, hole, 1))

    return Replay


def occupies_spawn_or_height(board):
    return bool(board[17] & 56 or board[18] & 120 or any(board[:6]))


def holes(board):
    empty = {
        (r, c) for r, row in enumerate(board) for c in range(10) if not row & 1 << c
    }
    open_cells = deque((0, c) for c in range(10) if (0, c) in empty)
    empty.difference_update(open_cells)
    while open_cells:
        r, c = open_cells.popleft()
        for neighbor in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if neighbor in empty:
                empty.remove(neighbor)
                open_cells.append(neighbor)
    return len(empty)


def move_board(board, active, hold, keys, rules):
    swap = int(keys[0] == 1)
    descriptor, cells = landing(board, hold if swap else active, keys[swap:], rules)
    filled = list(board)
    for row, col in cells:
        filled[row] |= 1 << col
    kept = [row for row in filled if row != FULL]
    lines = HEIGHT - len(kept)
    return [0] * lines + kept, lines, descriptor[-1], swap


def pending_change(queue, attack, lines, incoming, hole):
    pending_before = sum(rows for rows, _ in queue)
    cancelled = min(attack, pending_before)
    left = cancelled
    while left:
        wave, column = queue.popleft()
        if wave > left:
            queue.appendleft((wave - left, column))
        left = max(0, left - wave)
    pushed, pushed_hole = 0, 0
    if queue and not lines:
        pushed, pushed_hole = queue.popleft()
    if incoming:
        queue.append((incoming, hole))
    return (
        pending_before,
        cancelled,
        pushed,
        pushed_hole,
        sum(rows for rows, _ in queue),
    )


def fatal_alternatives(engine, rules, board, pieces, bank, combo, queue):
    batch = engine.enumerate([board], [pieces], [bank], [combo])
    active, hold, *preview = pieces
    exact = []
    for edge in range(batch.offsets[0], batch.offsets[1]):
        keys = tuple(map(int, lock_keys(batch.keys[edge])))
        placed = (hold or preview[0]) if keys[0] == 1 else active
        after, lines, spin, _ = move_board(board, active, placed, keys, rules)
        (new_bank, new_combo, attack), _, _ = score(
            lines, spin, bool(lines and not any(after)), bank, combo
        )
        assert np.array_equal(after, batch.boards[edge])
        assert batch.effects[edge][:4].tolist() == [new_bank, new_combo, lines, attack]
        if occupies_spawn_or_height(after):
            continue
        pending, cancelled, pushed, col, _ = pending_change(
            deque(queue), attack, lines, 0, 0
        )

        def safe(rows, column):
            projected = after[rows:] + [FULL ^ (1 << column)] * rows
            return not occupies_spawn_or_height(projected) and holes(projected) <= 50

        if not safe(pushed, col):
            continue
        robust = bool(lines) or all(
            safe(rows, hole)
            for rows in range(min(4, pending - cancelled) + 1)
            for hole in (range(10) if rows else (0,))
        )
        exact.append(
            dict(
                keys=keys,
                lines=lines,
                attack=attack,
                pushed=pushed,
                preserving=new_bank >= bank,
                robust_to_push=robust,
            )
        )
    robust = [row for row in exact if row["robust_to_push"]]
    return dict(
        legal=int(batch.offsets[1] - batch.offsets[0]),
        surviving=len(exact),
        preserving=sum(row["preserving"] for row in exact),
        robust=len(robust),
        robust_preserving=sum(row["preserving"] for row in robust),
        occupied_above_visible=any(board[:16]),
        witnesses=sorted(
            exact,
            key=lambda row: (
                not row["robust_to_push"],
                not row["preserving"],
                len(row["keys"]),
                row["keys"],
            ),
        )[:3],
    )


def replay(game, environment, rules, engine, cap, chance, deadline):
    trace = game["trajectory"]
    assert len(trace) == game["locks"] <= cap
    events = list(pressure_events(game["seed"], cap, chance))
    env = environment(game["seed"], events)
    state = env._reset()
    raw = tuple(map(PIECES.index, seed_draws(game["seed"], cap + 9)))
    board, queue = [0] * HEIGHT, deque()
    hold = cursor = 0
    bank = combo = -1
    counts, totals = Counter(), Counter()
    last_death = None
    first_pressure = None
    for index, event in enumerate(trace):
        expected = [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
        assert (
            expected == event["pieces_before"] == state.observation["pieces"].tolist()
        )
        if event["effect"][4]:
            alternatives = fatal_alternatives(
                engine, rules, board, expected, bank, combo, queue
            )
        active = expected[0]
        keys = lock_keys(event["keys"])
        swapped = keys[0] == 1
        placed = (hold or expected[2]) if swapped else active
        locked, lines, spin, swap = move_board(board, active, placed, keys, rules)
        pc = bool(lines and not any(locked))
        (after_bank, combo, attack), _, _ = score(lines, spin, pc, bank, combo)
        broke = bank >= 0 and after_bank < 0
        surge = payable(bank) if broke else 0
        incoming, hole = events[index]
        before, cancelled, pushed, col, pending = pending_change(
            queue, attack, lines, incoming, hole
        )
        board = locked[pushed:] + [FULL ^ (1 << col)] * pushed
        hole_count = holes(board)
        top_out_before = occupies_spawn_or_height(locked)
        top_out_after = occupies_spawn_or_height(board)
        death = top_out_before or top_out_after or hole_count > 50
        measured = {
            "incoming": incoming,
            "hole": hole if incoming else None,
            "pending_before": before,
            "pending_after": pending,
            "cancelled": cancelled,
            "pushed": pushed,
            "uncancelled": attack - cancelled,
            "surge": surge,
            "broke": broke,
        }
        assert board == event["board"]
        assert [after_bank, combo, lines, attack, death] == event["effect"]
        assert measured == event["pressure"]
        before_actual = env._garbage_pushed_rows
        state = env._step(np.asarray(event["keys"], dtype=np.int64))
        assert state.observation["b2b_combo_garbage"].tolist() == [
            after_bank,
            combo,
            pending,
        ]
        assert np.array_equal((env._board != 0) @ COLS, board)
        assert (
            int(state.reward["clear"]) == lines
            and int(state.reward["attack"]) == attack
        )
        assert bool(env._episode_ended) == death
        assert bool(state.reward["garbage_pushed"]) == bool(pushed)
        assert env._garbage_pushed_rows - before_actual == pushed
        assert list(queue) == [(r, c) for r, c, _ in env._garbage_queue]
        cursor += 1 + int(swap and not hold)
        hold = active if swap else hold
        assert (
            state.observation["pieces"].tolist()
            == event["pieces_after"]
            == [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
        )
        bank = after_bank
        if before:
            assert event["decision_reason"] not in PC_REASONS
        if incoming and first_pressure is None:
            first_pressure = index + 1
        totals.update(generated=attack, breaks=int(broke), surge=surge)
        counts.update(
            arrivals=int(incoming > 0),
            incoming=incoming,
            cancelled=cancelled,
            pushed=pushed,
            pushes=int(pushed > 0),
            uncancelled=attack - cancelled,
            pending_locks=int(before > 0),
            perfect_clears=int(pc),
        )
        if death:
            assert index + 1 == len(trace)
            last_death = dict(
                lock=index + 1,
                holes=hole_count,
                top_out_before_push=top_out_before,
                top_out_after_push=top_out_after,
                final_push=pushed,
                alternatives=alternatives,
            )
    assert bool(last_death) == game["own_death"]
    assert totals["generated"] == game["realized_attack"]
    assert totals["breaks"] == game["breaks"] and totals["surge"] == game["surge_bonus"]
    assert bank == game["terminal_bank"]
    terminal_pending = sum(rows for rows, _ in queue)
    assert (
        counts["incoming"] == counts["cancelled"] + counts["pushed"] + terminal_pending
    )
    assert {**counts, "terminal_pending": terminal_pending} == game["pressure"]
    censored = not last_death and len(trace) < cap
    cashable = None if censored else 0 if last_death else payable(bank)
    assert (
        censored == game["censored"]
        and cashable == game["cashable_terminal_surge_potential"]
    )
    timings = game["timings"]
    assert game["keys_ready_within_deadline"] == len(trace)
    assert game["misses"] == sum(t > deadline for t in timings)
    assert game["latency_ms"]["max"] == max(timings)
    return {
        "seed": game["seed"],
        "locks": len(trace),
        "death": last_death,
        "censored": censored,
        "stop_reason": game["stop_reason"],
        "generated": totals["generated"],
        "terminal_pending": terminal_pending,
        "terminal_bank": bank,
        "cashable": cashable,
        "breaks": totals["breaks"],
        "surge": totals["surge"],
        "first_arrival": first_pressure,
        **counts,
        "pc10_attempts": len(game["book"]["attempts"]),
        "pc10_completed": game["book"]["completed"],
        "misses": game["misses"],
        "latency_ms": game["latency_ms"],
    }


def summarize(rows, games, cap):
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "locks",
            "generated",
            "incoming",
            "arrivals",
            "cancelled",
            "pushed",
            "pushes",
            "pending_locks",
            "terminal_pending",
            "uncancelled",
            "breaks",
            "surge",
            "perfect_clears",
            "pc10_attempts",
            "pc10_completed",
            "misses",
        )
    }
    cashable = (
        None if any(r["censored"] for r in rows) else sum(r["cashable"] for r in rows)
    )
    return dict(
        **totals,
        scheduled_locks=cap * len(rows),
        deaths=sum(bool(r["death"]) for r in rows),
        censored=sum(r["censored"] for r in rows),
        completed=sum(r["locks"] == cap and not r["death"] for r in rows),
        cashable=cashable,
        forfeited_bank=sum(payable(r["terminal_bank"]) for r in rows if r["death"]),
        played_lock_app=(totals["generated"] + cashable) / totals["locks"]
        if cashable is not None and totals["locks"]
        else None,
        credit_per_scheduled_lock=(totals["generated"] + cashable) / (cap * len(rows))
        if cashable is not None
        else None,
        latency_ms=np.percentile(
            [ms for g in games for ms in g["timings"]], (50, 95, 99, 100)
        ).tolist(),
    )


def pc_attack(trace):
    bank = combo = -1
    counts = {"pc_event_attack": 0, "pc_nominal_flat_attack": 0}
    for event in trace:
        next_bank, next_combo, clears, attack, _ = event["effect"]
        if clears and not any(event["board"]):
            assert attack == (5 + int(bank >= 0)) * (4 + max(0, combo)) // 4
            counts["pc_event_attack"] += attack
            counts["pc_nominal_flat_attack"] += 5
        bank, combo = next_bank, next_combo
    return counts


def pc_profile(rows):
    keys = (
        "locks",
        "generated",
        "perfect_clears",
        "pc_event_attack",
        "pc_nominal_flat_attack",
    )
    profile = {key: sum(row[key] for row in rows) for key in keys}
    profile["medians"] = {key: median(row[key] for row in rows) for key in keys}
    profile["medians"]["generated_app"] = median(
        row["generated"] / row["locks"] for row in rows if row["locks"]
    )
    if all(row["cashable"] is not None for row in rows):
        profile["cashable"] = sum(row["cashable"] for row in rows)
        profile["medians"]["played_lock_app"] = median(
            (row["generated"] + row["cashable"]) / row["locks"]
            for row in rows
            if row["locks"]
        )
    for key in ("pc_event_attack", "pc_nominal_flat_attack"):
        profile[key + "_share_of_generated"] = (
            profile[key] / profile["generated"] if profile["generated"] else None
        )
    assert profile["pc_nominal_flat_attack"] == 5 * profile["perfect_clears"]
    return profile


def matched_guard(new, old):
    profile_fields = {"episodes", "control_episodes", "pressure"}
    assert {k: v for k, v in new.items() if k not in profile_fields} == {
        k: v for k, v in old.items() if k not in profile_fields
    }
    assert new["pressure"]["reference_id"] == old["pressure"]["reference_id"]
    rows = []
    for old_game, new_game in zip(old["episodes"], new["episodes"], strict=True):
        assert old_game["seed"] == new_game["seed"]
        shared = 0
        first = None
        for i, (a, b) in enumerate(
            zip(old_game["trajectory"], new_game["trajectory"]), 1
        ):
            assert (a["pressure"]["incoming"], a["pressure"]["hole"]) == (
                b["pressure"]["incoming"],
                b["pressure"]["hole"],
            )
            if first is None and (a["keys"], a["board"], a["effect"]) != (
                b["keys"],
                b["board"],
                b["effect"],
            ):
                first = {
                    "lock": i,
                    "old_reason": a["decision_reason"],
                    "new_reason": b["decision_reason"],
                    "pending": a["pressure"]["pending_before"],
                    "old_keys": lock_keys(a["keys"]),
                    "new_keys": lock_keys(b["keys"]),
                }
            shared += first is None
        rows.append(
            dict(
                seed=old_game["seed"],
                original_locks=old_game["locks"],
                revised_locks=new_game["locks"],
                shared_prefix=shared,
                first_divergence=first,
                original_rescues=old_game["reasons"].get("immediate_rescue", 0),
                revised_rescues=new_game["reasons"].get("immediate_rescue", 0),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pressure", "zero", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--previous-pressure", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Expected a fresh verification report")
    pressure, zero = (
        json.loads(path.read_bytes()) for path in (args.pressure, args.zero)
    )
    fixed = {"seeds", "episodes", "control_episodes", "pressure"}
    assert {k: v for k, v in pressure.items() if k not in fixed} == {
        k: v for k, v in zero.items() if k not in fixed
    }
    law = pressure["pressure"]
    chance = law["chance"]
    assert 0 < chance <= 1 and law["law"] == f"chance-{chance}-uniform1to4-v1"
    assert law["reference_id"] == sha256(law["law"].encode()).hexdigest()
    cap = pressure["cap"]
    matched = {g["seed"]: g for g in zero["episodes"]}
    rules, env, engine = shapes_and_kicks(), pressure_environment(), load_rollout()
    games = pressure["episodes"]
    assert [g["seed"] for g in games] == pressure["seeds"]
    rows = [
        replay(g, env, rules, engine, cap, chance, pressure["deadline_ms"])
        for g in games
    ]
    zero_reference = []
    zero_env = core()
    for row, game in zip(rows, games, strict=True):
        row.update(pc_attack(game["trajectory"]))
        ref = matched[row["seed"]]
        assert ref["locks"] == cap and not ref["own_death"] and not ref["censored"]
        assert verify_keys(ref, zero_env, rules) == cap
        zero_reference.append(
            dict(
                seed=row["seed"],
                locks=cap,
                generated=ref["realized_attack"],
                payable=ref["cashable_terminal_surge_potential"],
                cashable=ref["cashable_terminal_surge_potential"],
                pc10=ref["book"]["completed"],
                perfect_clears=sum(
                    not any(event["board"]) for event in ref["trajectory"]
                ),
                **pc_attack(ref["trajectory"]),
            )
        )
    out = dict(
        pressure_scope=law,
        pressure_sha256=digest(args.pressure),
        reference_sha256=digest(args.zero),
        rows=rows,
        pressure=summarize(rows, games, cap),
        zero=zero_reference,
        pc_attack_profile={
            "pressure": pc_profile(rows),
            "zero": pc_profile(zero_reference),
        },
    )
    if args.previous_pressure:
        previous = json.loads(args.previous_pressure.read_bytes())
        out["previous_pressure_sha256"] = digest(args.previous_pressure)
        out["guard_comparison"] = matched_guard(pressure, previous)
    args.output.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(json.dumps(out["pressure"]), flush=True)
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
