"""Verify the full-leaf live panel against its archived same-seed control."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

from chain_audit import assert_live, payable, seed_draws, shapes_and_kicks
from column_pc_repair import COLS
from known_book_keycheck import core
from mcts_pc_options import independent_step, lock_keys


MATCHED = (
    "checkpoint_sha256",
    "book_sha256",
    "overlay_sha256",
    "opening_table_sha256",
    "repair_library_sha256",
    "salvage_library_sha256",
    "library_sha256",
    "prefetch_forced_exit",
    "fallback_finish",
    "warm_credit_target",
    "device",
    "leaves",
    "sims",
    "total_attack_credit",
    "pc_prior_bonus",
    "decision_ms",
    "deadline_ms",
    "planner_ms",
    "fallback_ms",
    "planner_nodes",
    "cache_bits",
    "cap",
)
PIECES = "?IJLOSTZ"


def verify_keys(game, environment, rules):
    trace = game["trajectory"]
    if len(trace) != game["locks"]:
        raise ValueError("Wrong lock count")
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=game["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()
    raw = [PIECES.index(p) for p in seed_draws(game["seed"], len(trace) + 8)]
    cursor = hold = generated = breaks = 0
    board, bank, combo = [0] * 40, -1, -1
    for event in trace:
        expected = [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
        actual = state.observation["pieces"].tolist()
        if actual != expected or actual != event["pieces_before"]:
            raise ValueError("Public raw sequence disagrees before the lock")
        keys = lock_keys(event["keys"])
        plays_hold = keys[0] == 1
        independent_record = {**event, "effect": [*event["effect"][:4], 0]}
        before_bank = bank
        piece_for_hold = (hold or actual[2]) if plays_hold else hold
        board, bank, combo, side_hold = independent_step(
            board, actual[0], piece_for_hold, bank, combo, independent_record, rules
        )
        breaks += int(before_bank >= 0 > bank)
        dead = False
        try:
            assert_live(board)
        except AssertionError:
            dead = True
        if dead != bool(event["effect"][4]):
            raise ValueError("Independent rules disagree with reported survival")
        if plays_hold:
            cursor += int(not hold)
            hold = actual[0]
        cursor += 1
        state = env._step(np.asarray(event["keys"], dtype=np.int64))
        actual_bank, actual_combo, pending = map(
            int, state.observation["b2b_combo_garbage"]
        )
        attack = int(state.reward["attack"])
        actual_effects = [
            actual_bank,
            actual_combo,
            int(state.reward["clear"]),
            attack,
            int(env._episode_ended),
        ]
        if (
            pending
            or side_hold != hold
            or actual_effects != event["effect"]
            or state.observation["pieces"].tolist() != event["pieces_after"]
            or state.observation["pieces"].tolist()
            != [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
            or ((env._board != 0) @ COLS).tolist() != event["board"]
        ):
            raise ValueError("Production key replay differs from reported transition")
        generated += attack
    if (
        generated != game["realized_attack"]
        or bank != game["terminal_bank"]
        or breaks != game["breaks"]
        or bool(env._episode_ended) != game["own_death"]
    ):
        raise ValueError("Production replay disagrees with terminal ledger")
    cashable = None if game["censored"] else (0 if game["own_death"] else payable(bank))
    if cashable != game["cashable_terminal_surge_potential"]:
        raise ValueError("Production replay disagrees with terminal payable bank")
    return len(trace)


def verify_rounds(game, worlds, sim_cap, leaves):
    counts = Counter()
    rounds = []
    effective = []
    cutoff = []
    return_offsets = []
    for row in game["book"]["full_leaf_turns"]:
        lock = row["lock"]
        counts[row["reason"]] += 1
        counts["worker_outlived_cutoff"] += int(row["worker_outlived_cutoff"])
        counts["round_budget_limited"] += int(row["budget_limited"])
        cutoff.append(row["cutoff_ms"])
        previous = np.zeros(worlds, dtype=np.int64)
        receipts = row["rounds"]
        for r in receipts:
            work = np.asarray(r["simulations"])
            increment = work - previous
            if (
                len(work) != worlds
                or np.any(increment < 0)
                or np.any(increment > leaves)
                or np.any(work > sim_cap)
                or np.any(work <= 0)
                or r["accepted"] != (r["ready_ms"] <= row["cutoff_ms"])
            ):
                raise ValueError(
                    "Unexpected world count, round budget, or deadline receipt"
                )
            previous = work
            counts["late_round_receipt"] += int(not r["accepted"])
        accepted = [r for r in receipts if r["accepted"]]
        counts["without_accepted_round"] += int(not accepted)
        counts["without_aggregate"] += int(not accepted or accepted[-1]["keys"] is None)
        if accepted:
            rounds.append(len(accepted))
        if row["reason"] == "anytime_mcts":
            played = game["trajectory"][lock - 1] if lock <= game["locks"] else None
            if played is None:
                if lock != game["locks"] + 1 or not game["misses"]:
                    raise ValueError("Published aggregate was never played")
                counts["aggregate_not_played_by_deadline"] += 1
            if (
                not accepted
                or (
                    played is not None
                    and tuple(accepted[-1]["keys"] or ()) != lock_keys(played["keys"])
                )
                or sum(accepted[-1]["simulations"])
                != game["completed_simulations_by_decision"][lock - 1]
            ):
                raise ValueError("Live action is not the final timely aggregate")
            return_offsets.append(accepted[-1]["ready_ms"])
            effective.append(min(accepted[-1]["simulations"]))
        elif accepted and accepted[-1]["keys"] is not None:
            raise ValueError("A ready aggregate failed to publish")
    return counts, rounds, effective, cutoff, return_offsets


def results(live, baseline):
    if any(live[k] != baseline[k] for k in MATCHED):
        raise ValueError("Live run is not matched to the baseline settings")
    if live["full_leaf_worlds"] < 2 or live["leaves"] != 16:
        raise ValueError("Expected the full-leaf variant")
    base = {g["seed"]: g for g in baseline["episodes"]}
    rules = shapes_and_kicks()
    environment = core()
    details = []
    all_rounds, all_simulations, cutoffs, offsets, times = [], [], [], [], []
    reasons = Counter()
    checked_live = checked_base = 0
    for game in live["episodes"]:
        seed = game["seed"]
        ctrl = base[seed]
        checked_live += verify_keys(game, environment, rules)
        checked_base += verify_keys(ctrl, environment, rules)
        counts, rounds, simulated, limits, ready = verify_rounds(
            game, live["full_leaf_worlds"], live["sims"], live["leaves"]
        )
        reasons.update(counts)
        all_rounds.extend(rounds)
        all_simulations.extend(simulated)
        cutoffs.extend(limits)
        offsets.extend(ready)
        times.extend(game["timings"])
        details.append(
            {
                "seed": seed,
                "live_locks": game["locks"],
                "baseline_locks": ctrl["locks"],
                "live_generated": game["realized_attack"],
                "baseline_generated": ctrl["realized_attack"],
                "live_payable": game["cashable_terminal_surge_potential"],
                "baseline_payable": ctrl["cashable_terminal_surge_potential"],
                "misses": game["misses"],
                "censored": game["censored"],
                "died": game["own_death"],
                "breaks": game["breaks"],
                "reasons": game["reasons"],
            }
        )
    if "tensorflow" in sys.modules:
        raise RuntimeError("Independent replay imported TensorFlow")
    comparable = (
        len(details) == len(live["seeds"])
        and all(r["live_locks"] == r["baseline_locks"] == live["cap"] for r in details)
        and not any(
            r["censored"] or r["misses"] or r["died"] or r["breaks"] for r in details
        )
    )
    if comparable:
        deltas = np.asarray(
            [
                r["live_generated"]
                + r["live_payable"]
                - r["baseline_generated"]
                - r["baseline_payable"]
                for r in details
            ]
        )
        rng = np.random.default_rng(55639)
        drawn = rng.integers(len(deltas), size=(20_000, len(deltas)))
        ci = np.quantile(deltas[drawn].mean(axis=1) / live["cap"], (0.025, 0.975))
    else:
        deltas = None
        ci = None
    totals = {}
    for label in ("live", "baseline"):
        fields = ("locks", "generated", "payable")
        ledger = {
            k: sum(r[f"{label}_{k}"] for r in details)
            for k in fields
            if all(r[f"{label}_{k}"] is not None for r in details)
        }
        if comparable:
            ledger["app"] = (ledger["generated"] + ledger["payable"]) / ledger["locks"]
        totals[label] = ledger
    return {
        "comparison_complete": comparable,
        "totals": totals,
        "matched_credit_delta": int(deltas.sum()) if deltas is not None else None,
        "seed_wins": int(np.count_nonzero(deltas > 0)) if deltas is not None else None,
        "seed_ties": int(np.count_nonzero(deltas == 0)) if deltas is not None else None,
        "checked_live_locks": checked_live,
        "checked_baseline_locks": checked_base,
        "search_outcomes": dict(reasons),
        "median_accepted_rounds": median(all_rounds) if all_rounds else None,
        "median_simulations_per_published_world": (
            median(all_simulations) if all_simulations else None
        ),
        "median_cutoff_ms": median(cutoffs) if cutoffs else None,
        "median_aggregate_ready_ms": median(offsets) if offsets else None,
        "p95_key_ready_ms": float(np.quantile(times, 0.95)),
        "max_key_ready_ms": max(times),
        "paired_app_ci95": ci.tolist() if ci is not None else None,
        "seeds": details,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("live", "baseline", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pool-with", type=Path)
    a = p.parse_args()
    live, baseline = (p.read_bytes() for p in (a.live, a.baseline))
    evaluation = json.loads(live)
    pooled_sha = None
    if a.pool_with:
        other_bytes = a.pool_with.read_bytes()
        other = json.loads(other_bytes)
        if any(
            other[k] != evaluation[k] for k in (*MATCHED, "full_leaf_worlds")
        ) or set(other["seeds"]).intersection(evaluation["seeds"]):
            p.error("Pooling requires matched settings and no repeated seed")
        pooled_sha = sha256(other_bytes).hexdigest()
        evaluation["seeds"] += other["seeds"]
        evaluation["episodes"] += other["episodes"]
    result = results(evaluation, json.loads(baseline))
    with a.out.open("x") as handle:
        json.dump(
            {
                "live_sha256": sha256(live).hexdigest(),
                "baseline_sha256": sha256(baseline).hexdigest(),
                "pooled_live_sha256": pooled_sha,
                **result,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "seeds"}, indent=2))


if __name__ == "__main__":
    main()
