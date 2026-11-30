"""Evaluate a bounded observation-only emergency two-lock pressure guard."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_audit import shapes_and_kicks
from mcts_pc_options import lock_keys
from pressure_preterminal_audit import (
    Audit,
    HORIZON,
    consume,
    forecast_action,
    height,
    infer_next,
    pad,
    project,
)
from pressure_preterminal_followup import public_probability
from public_pressure_verify import COLS, pressure_environment
from retro_reentry import load_rollout

HEIGHT_GATE = 24
GUARD_MS = 20
DEADLINE_MS = 100
RESERVE_MS = 12
ARRIVAL_WEIGHTS = (340, 15, 15, 15, 15)
PROBABILITY_UNIT = 10 * sum(ARRIVAL_WEIGHTS) * 10


@dataclass(frozen=True)
class View:
    board: tuple
    pieces: tuple
    bank: int
    combo: int
    packets: tuple


class GuardTimeout(Exception):
    pass


class PublicHistory:
    """Reconstruct the full board and packet lengths from observed turns."""

    def __init__(self, rules):
        self.rules = rules
        self.before = None
        self.action = None

    def observe(self, observation):
        visible = tuple(((observation["board"][..., 0] != 0) @ COLS).tolist())
        pieces = tuple(observation["pieces"].tolist())
        bank, combo, pending = map(int, observation["b2b_combo_garbage"])
        if len(visible) != 24 or len(pieces) != 7:
            raise ValueError("Expected the ordinary public board and preview")
        if self.before is None:
            if any(visible) or pending or bank != -1:
                raise ValueError("Public history starts at a blank zero-pending reset")
            current = View((0,) * 40, pieces, bank, combo, ())
        else:
            if self.action is None:
                raise ValueError("Missing keys for the previous public observation")
            old = self.before
            board, packets, _ = infer_next(self.action, old.packets, visible, pending)
            consumed, held = consume(old.pieces, self.action.keys)
            previous = old.pieces[0], *old.pieces[2:]
            raw = pieces[0], *pieces[2:]
            if (
                pieces[1] != held
                or raw[: 6 - consumed] != previous[consumed:]
                or (bank, combo) != (self.action.bank, self.action.combo)
            ):
                raise ValueError("Public queue or scoring disagrees with previous keys")
            current = View(board, pieces, bank, combo, packets)
        self.before, self.action = current, None
        return current

    def transition(self, keys):
        view = self.before
        if view is None:
            raise ValueError("Observe the current public state before committing")
        return forecast_action(
            view.board, view.pieces, view.bank, view.combo, keys, self.rules
        )

    def commit(self, keys):
        self.action = self.transition(keys)


class EmergencyGuard:
    """Permit a bank spend only when exact two-lock survival improves."""

    def __init__(self, actions):
        self.actions = actions

    def choose(self, view, started, incumbent):
        if height(view.board) < HEIGHT_GATE:
            return {"status": "below_height"}
        if view.bank < 0:
            return {"status": "inactive_bank"}
        if incumbent.bank < view.bank:
            return {"status": "incumbent_spends"}
        hard = started + (DEADLINE_MS - RESERVE_MS) / 1000
        deadline = min(hard, started + GUARD_MS / 1000)
        checked = 0
        cache = {}

        def tick():
            if perf_counter() >= deadline:
                raise GuardTimeout

        def second(board, pieces, bank, combo, packets):
            nonlocal checked
            key = board, pieces, bank, combo, packets
            if key not in cache:
                tick()
                max_tenths = 0
                for action in self.actions(board, pieces, bank, combo):
                    tick()
                    outcomes, _ = project(action, packets)
                    alive = sum(safe for _, safe in outcomes)
                    tenths = 10 * alive // len(outcomes)
                    max_tenths = max(max_tenths, tenths)
                    if max_tenths == 10:
                        break
                checked += 1
                cache[key] = max_tenths
            return cache[key]

        def survival(first):
            used, hold = consume(view.pieces, first.keys)
            raw = (view.pieces[0], *view.pieces[2:])[used:]
            visible = raw[0], hold, *raw[1:], *((1,) * (6 - len(raw)))
            outcomes, remaining = project(first, view.packets)
            total = 0
            for board, alive in outcomes:
                if not alive:
                    continue
                for arrival, weight in enumerate(ARRIVAL_WEIGHTS):
                    tick()
                    packets = remaining + ((arrival,) if arrival else ())
                    total += weight * second(
                        board, visible, first.bank, first.combo, packets
                    )
            return 10 * total // len(outcomes)

        try:
            tick()
            moves = self.actions(view.board, view.pieces, view.bank, view.combo)
            tick()
            preserving = [p for p in moves if p.bank >= view.bank]
            spending = [p for p in moves if p.bank < view.bank]
            if not spending:
                return {"status": "no_spending_action", "candidates": len(moves)}
            best_keep = 0
            for move in preserving:
                best_keep = max(best_keep, survival(move))
                if 10 * best_keep >= 9 * PROBABILITY_UNIT:
                    return {
                        "status": "preserve_adequate",
                        "candidates": len(moves),
                        "second_states": checked,
                        "best_keep_lower": best_keep,
                    }
            for move in sorted(spending, key=lambda m: (len(m.keys), m.keys)):
                if survival(move) == PROBABILITY_UNIT:
                    tick()
                    return {
                        "status": "licensed",
                        "keys": move.keys,
                        "candidates": len(moves),
                        "second_states": checked,
                        "best_keep": best_keep,
                        "licensed_survival": PROBABILITY_UNIT,
                    }
            return {
                "status": "no_certain_spend",
                "candidates": len(moves),
                "second_states": checked,
                "best_keep": best_keep,
            }
        except GuardTimeout:
            return {"status": "timeout", "second_states": checked}


def independence_check(row, view, audit, index):
    actual, old = audit.factual[index]
    keys = row["keys"]
    replacement = forecast_action(
        view.board, view.pieces, view.bank, view.combo, keys, audit.rules
    )
    probability = public_probability(audit, actual, replacement, 2, 0.15)
    if "limit" in probability:
        return False, probability
    certified = (
        replacement.bank < view.bank
        and probability["original_probability"] > 1 - 1e-12
        and probability["best_preserving_probability"] < 0.9 - 1e-12
        and abs(
            probability["best_preserving_probability"]
            - row["best_keep"] / PROBABILITY_UNIT
        )
        < 1e-12
    )
    result = {
        **probability,
        "archive_already_spent": old.bank < actual.bank,
        "licensed_path": audit.play(actual, [keys], HORIZON, True),
        "archive_path": audit.play(actual, [old.keys], HORIZON, True),
    }
    return certified, result


def run_game(environment, game, audit):
    trace = game["trajectory"]
    env = environment(game["seed"], audit.events)
    state = env._reset()
    history = PublicHistory(audit.rules)
    guard = EmergencyGuard(audit.actions)
    records = []
    for i, event in enumerate(trace[:-1]):
        started = perf_counter()
        actual_keys = lock_keys(event["keys"])
        goal = started + (DEADLINE_MS - RESERVE_MS) / 1000
        view = history.observe(state.observation)
        incumbent = history.transition(actual_keys)
        verdict = guard.choose(view, started, incumbent)
        selected = verdict.get("keys", actual_keys)
        ready = perf_counter()
        if verdict["status"] == "licensed" and ready >= goal:
            selected = actual_keys
            verdict = {"status": "late_abstain"}
        if selected != actual_keys:
            history.transition(selected)
        buffer = pad(selected)
        ended = perf_counter()
        if verdict["status"] == "licensed" and ended >= goal:
            buffer = pad(actual_keys)
            ended = perf_counter()
            verdict = {"status": "late_abstain"}
        original, _ = audit.factual[i]
        if (view.board, view.pieces, view.packets, view.bank, view.combo) != (
            original.board,
            audit.visible(original),
            tuple(n for n, _ in original.queue),
            original.bank,
            original.combo,
        ):
            raise ValueError("Ordinary observation interface failed native parity")
        row = {
            "lock": i + 1,
            "height": height(view.board),
            "bank": view.bank,
            "status": verdict["status"],
            "guard_ready_ms": 1000 * (ready - started),
            "key_ready_ms": 1000 * (ended - started),
            "actual_keys": actual_keys,
            "decision_reason": event["decision_reason"],
            **verdict,
        }
        if verdict["status"] == "licensed":
            verified, extra = independence_check(row, view, audit, i)
            row.update(verified=verified, independent=extra, serialized=buffer.tolist())
            original_ready = game["timings"][i]
            row["archive_key_ms"] = original_ready
            row["serial_estimate_ms"] = original_ready + row["key_ready_ms"]
            row["serial_estimate_fits_reserve"] = (
                row["serial_estimate_ms"] <= DEADLINE_MS - RESERVE_MS
            )
        records.append(row)
        history.commit(actual_keys)
        state = env._step(pad(actual_keys))
    return records


def stats(rows):
    alarms = [r for r in rows if r["status"] == "licensed"]
    entered = [r for r in rows if r["status"] not in ("below_height", "inactive_bank")]
    return {
        "turns": len(rows),
        "entered_guard": len(entered),
        "status": dict(Counter(r["status"] for r in rows)),
        "licenses": len(alarms),
        "false_licenses": sum(not r["verified"] for r in alarms),
        "new_relative_to_archive": sum(
            not r["independent"]["archive_already_spent"] for r in alarms
        ),
        "late_keys": sum(r["key_ready_ms"] > DEADLINE_MS for r in rows),
        "max_key_ms": max(r["key_ready_ms"] for r in rows),
        "max_license_key_ms": max((r["key_ready_ms"] for r in alarms), default=None),
        "entered_p95_key_ms": float(
            np.quantile([r["key_ready_ms"] for r in entered], 0.95)
        )
        if entered
        else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a fresh report path")
    source = a.source.read_bytes()
    data = json.loads(source)
    if data["pressure"]["chance"] != 0.15 or len(data["episodes"]) != 8:
        raise ValueError("Exact pressure guard requires the 15% reference law")
    env_type, rules = pressure_environment(), shapes_and_kicks()
    engine = type(load_rollout())(max_holes=None)
    result = []
    for game in data["episodes"]:
        audit = Audit(engine, rules, env_type, game, data["cap"], 0.15)
        rows = run_game(env_type, game, audit)
        result.append(
            {
                "seed": game["seed"],
                "death": game["locks"],
                "rows": rows,
                "summary": stats(rows),
            }
        )
        print(game["seed"], stats(rows), flush=True)
        audit.actions.cache_clear()
    all_rows = [r for game in result for r in game["rows"]]
    if len(all_rows) != 753 or "tensorflow" in sys.modules:
        raise ValueError("Guard did not cover the CPU-only preterminal census")
    report = {
        "source_sha256": sha256(source).hexdigest(),
        "height_gate": HEIGHT_GATE,
        "guard_budget_ms": GUARD_MS,
        "hard_deadline_ms": DEADLINE_MS,
        "reserve_ms": RESERVE_MS,
        "probability_unit": PROBABILITY_UNIT,
        "summary": stats(all_rows),
        "games": result,
    }
    with a.output.open("x") as f:
        json.dump(report, f, separators=(",", ":"))
        f.write("\n")
    print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
