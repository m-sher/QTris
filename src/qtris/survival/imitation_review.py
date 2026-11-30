"""Compare the deployed imitation player and its fallback in matched games."""

from collections import Counter
from itertools import islice, pairwise

import numpy as np

from .controller import Controller
from .game import MatchedEnv, PressureLaw

MAX_REVIEW_SEEDS = 16
MAX_REVIEW_LOCKS = 192
DEADLINE_MS = 100
STRENGTH_APP = 1.1
HISTORICAL_SEEDS = frozenset({0, 1, 2})
_SEED_MODULUS = 2**31 - 1


def _native_seed(seed):
    return seed % _SEED_MODULUS or _SEED_MODULUS - 1


def _review_seeds(seeds, training_seeds, locks):
    selected = tuple(islice(seeds, MAX_REVIEW_SEEDS + 1))
    if not 1 <= len(selected) <= MAX_REVIEW_SEEDS:
        raise ValueError(f"review requires 1 to {MAX_REVIEW_SEEDS} paired seeds")
    if type(locks) is not int or not 1 <= locks <= MAX_REVIEW_LOCKS:
        raise ValueError(f"review requires 1 to {MAX_REVIEW_LOCKS} locks per game")
    if any(type(seed) is not int or not 0 <= seed < _SEED_MODULUS for seed in selected):
        raise ValueError("review seeds must fit the native generator")
    worlds = {_native_seed(seed) for seed in selected}
    if len(worlds) != len(selected):
        raise ValueError("review seeds must identify distinct native generator states")
    if worlds & {_native_seed(seed) for seed in training_seeds}:
        raise ValueError("review requires seeds held out from training")
    return selected


def _latency(timings):
    return dict(
        zip(
            ("median", "p95", "p99", "max"),
            np.percentile(timings, [50, 95, 99, 100]).tolist(),
        )
    )


def _episode_metrics(row, timings, locks):
    bank = row["bank_path"]
    surviving_bank = bank[:-1] if row["own_death"] else bank
    row.update(
        completed_cap=row["locks"] == locks and not row["own_death"],
        first_activation_lock=next(
            (lock for lock, value in enumerate(surviving_bank, start=1) if value >= 0),
            None,
        ),
        final_bank=bank[-1] if bank else -1,
        maximum_bank=max(bank, default=-1),
        bank_increments_after_activation=sum(
            b > a >= 0 for a, b in pairwise(surviving_bank)
        ),
        decisions=len(timings),
        failed_inference_attempts=row["inference_attempts"] - row["neural_decisions"],
        deadline_fallbacks=row["reasons"].get("deadline_fallback", 0),
        latency_ms=_latency(timings),
        deadline_misses=sum(ms > DEADLINE_MS for ms in timings),
    )
    row["strength_checks"] = {
        "survived_cap": row["completed_cap"],
        "runtime": not (row["deadline_misses"] or row["coverage_failures"]),
        "zero_breaks": row["breaks"] == 0,
        "bank_growth_after_activation": row["bank_increments_after_activation"] > 0,
        "paid_setup_combo": row["paid_setup_combos"] > 0,
        "overall_app": row["productive_app"] is not None
        and row["productive_app"] > STRENGTH_APP,
        "last_half_app": row["last_half_app"] is not None
        and row["last_half_app"] > STRENGTH_APP,
    }


def _aggregate(rows, timings, common_locks):
    locks = sum(row["locks"] for row in rows)
    attack = sum(row["productive_attack"] for row in rows)
    common_attack = sum(row["common_prefix_productive_attack"] for row in rows)
    decisions = len(timings)
    neural = sum(row["neural_decisions"] for row in rows)
    reasons = Counter()
    for row in rows:
        reasons.update(row["reasons"])
    return dict(
        capped_locks=locks,
        own_deaths=sum(row["own_death"] for row in rows),
        completed_games=sum(row["completed_cap"] for row in rows),
        games_activated=sum(row["first_activation_lock"] is not None for row in rows),
        games_with_bank_growth=sum(
            row["bank_increments_after_activation"] > 0 for row in rows
        ),
        bank_increments_after_activation=sum(
            row["bank_increments_after_activation"] for row in rows
        ),
        breaks=sum(row["breaks"] for row in rows),
        productive_attack=attack,
        productive_app=attack / locks if locks else None,
        common_prefix_productive_attack=common_attack,
        common_prefix_productive_app=common_attack / common_locks
        if common_locks
        else None,
        paid_setup_combos=sum(row["paid_setup_combos"] for row in rows),
        combo_uplift=sum(row["combo_uplift"] for row in rows),
        decisions=decisions,
        inference_attempts=sum(row["inference_attempts"] for row in rows),
        failed_inference_attempts=sum(row["failed_inference_attempts"] for row in rows),
        neural_decisions=neural,
        neural_decision_rate=neural / decisions,
        games_using_inference=sum(row["neural_decisions"] > 0 for row in rows),
        candidate_capacity_fallbacks=reasons["candidate_capacity_fallback"],
        deadline_fallbacks=reasons["deadline_fallback"],
        exact_gate_rescues=sum(
            reasons[reason]
            for reason in ("immediate_rescue", "forced_spend", "uncertain_last_chance")
        ),
        incomplete_candidate_decisions=sum(
            row["incomplete_candidate_decisions"] for row in rows
        ),
        coverage_failures=sum(row["coverage_failures"] for row in rows),
        deadline_misses=sum(row["deadline_misses"] for row in rows),
        latency_ms=_latency(timings),
        reasons=dict(reasons),
    )


def _continuation_gate(imitation, fallback, pairs):
    criteria = {
        "capped_locks_at_least_fallback": imitation["capped_locks"]
        >= fallback["capped_locks"],
        "deaths_at_most_fallback": imitation["own_deaths"] <= fallback["own_deaths"],
        "activated_games_at_least_fallback": imitation["games_activated"]
        >= fallback["games_activated"],
        "bank_growth_in_at_least_one_game_and_at_least_fallback": imitation[
            "games_with_bank_growth"
        ]
        >= max(1, fallback["games_with_bank_growth"]),
        "zero_imitation_breaks": imitation["breaks"] == 0,
        "zero_deadline_misses_for_both": (
            imitation["deadline_misses"] == fallback["deadline_misses"] == 0
        ),
        "zero_coverage_failures_for_both": (
            imitation["coverage_failures"] == fallback["coverage_failures"] == 0
        ),
        "complete_candidate_coverage_for_both": (
            imitation["incomplete_candidate_decisions"]
            == fallback["incomplete_candidate_decisions"]
            == 0
        ),
        "zero_deadline_fallbacks_for_both": (
            imitation["deadline_fallbacks"] == fallback["deadline_fallbacks"] == 0
        ),
        "zero_failed_imitation_inference_attempts": (
            imitation["failed_inference_attempts"] == 0
        ),
        "inference_used_in_every_imitation_game": (
            imitation["games_using_inference"] == len(pairs)
        ),
    }
    earlier_stops = []
    for pair in pairs:
        trial, control = pair["imitation"], pair["fallback"]
        trial_survived = trial["locks"] - trial["own_death"]
        control_survived = control["locks"] - control["own_death"]
        if trial_survived < control_survived:
            earlier_stops.append(pair["seed"])
    return dict(
        passed=all(criteria.values()),
        criteria=criteria,
        strict_improvement_required=False,
        no_earlier_stops_required=False,
        earlier_stop_seeds=earlier_stops,
    )


def review_imitation(controller, *, seeds, locks, training_seeds):
    """Run bounded autonomous pairs under fresh zero-garbage worlds."""
    from .experiment import run_episode

    seeds = _review_seeds(seeds, training_seeds, locks)
    law = PressureLaw()
    policies = {"imitation": controller, "fallback": Controller()}
    timings_by_policy = {name: [] for name in policies}
    pairs = []
    for seed in seeds:
        pair = {"seed": seed}
        for name, policy in policies.items():
            env = MatchedEnv(seed, law, locks)
            row = run_episode(policy, env, locks, record_review_details=True)
            timings = row.pop("timings")
            timings_by_policy[name].extend(timings)
            _episode_metrics(row, timings, locks)
            pair[name] = row
        common_locks = min(pair[name]["locks"] for name in policies)
        pair["common_prefix_locks"] = common_locks
        for name in policies:
            row = pair[name]
            prefix_attack = sum(row.pop("productive_attack_path")[:common_locks])
            row["common_prefix_productive_attack"] = prefix_attack
            row["common_prefix_productive_app"] = (
                prefix_attack / common_locks if common_locks else None
            )
        pairs.append(pair)

    common_locks = sum(pair["common_prefix_locks"] for pair in pairs)
    aggregate = {
        name: _aggregate(
            [pair[name] for pair in pairs], timings_by_policy[name], common_locks
        )
        for name in policies
    }
    strength_seeds = [
        pair["seed"]
        for pair in pairs
        if pair["imitation"]["neural_decisions"]
        and all(pair["imitation"]["strength_checks"].values())
    ]
    return dict(
        law=law.name,
        seed_set="historical" if set(seeds) == HISTORICAL_SEEDS else "held_out",
        seeds=list(seeds),
        locks_per_game=locks,
        max_seeds=MAX_REVIEW_SEEDS,
        max_locks_per_game=MAX_REVIEW_LOCKS,
        deadline_ms=DEADLINE_MS,
        common_prefix_locks=common_locks,
        pairs=pairs,
        aggregate=aggregate,
        continuation_gate=_continuation_gate(**aggregate, pairs=pairs),
        strength_gate=dict(
            passed=len(strength_seeds) == len(seeds),
            app_strictly_above=STRENGTH_APP,
            inference_required_in_every_game=True,
            passed_seeds=strength_seeds,
        ),
    )
