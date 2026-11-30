"""Paired, frozen-policy labels and pressure-group qualification."""

from dataclasses import dataclass
from itertools import combinations
from random import Random
from math import log, sqrt

import numpy as np

from .game import MatchedEnv, timed_choice


HORIZON = 24


@dataclass(frozen=True)
class Outcome:
    observed: int
    died: bool
    activated: bool
    productive: int
    breaks: int

    @property
    def resolved(self):
        return self.died or self.observed == HORIZON


def forced_outcome(env, controller, position, candidate):
    """Run one first-action intervention in a private copy of the same world."""
    game = env.fork()
    policy = controller.fork()
    policy.commit(position, candidate)
    keys = candidate.keys
    attack = breaks = 0
    activated = died = False
    count = 0
    for step in range(HORIZON):
        result = game.play(keys)
        count += 1
        attack += result.productive
        breaks += int(result.broke)
        activated |= result.bank >= 0 and not result.died
        died = result.died
        if died or step + 1 == HORIZON:
            break
        decision, action, _ = timed_choice(policy, result.observation)
        if action is None:
            died = decision.reason == "no_executable_move"
            break
        keys = action
    return Outcome(count, died, activated, attack, breaks)


def targets(position, outcomes, inactive):
    shape = position.inputs["mask"].shape
    labels = {}
    for prefix, dims in (
        ("hazard", (*shape, HORIZON)),
        ("activation", shape),
        ("productive", shape),
    ):
        labels[prefix + "_target"] = np.zeros(dims, dtype=np.float32)
        labels[prefix + "_mask"] = np.zeros(dims, dtype=bool)
    labels["immediate_productive"] = np.zeros(shape, np.float32)
    for index, outcome in outcomes.items():
        labels["hazard_mask"][0, index, : outcome.observed] = True
        if outcome.died:
            labels["hazard_target"][0, index, outcome.observed - 1] = 1
        labels["activation_mask"][0, index] = inactive and (
            outcome.resolved or outcome.activated
        )
        labels["activation_target"][0, index] = outcome.activated
        candidate = position.candidates[index]
        immediate = candidate.immediate_productive or 0
        labels["immediate_productive"][0, index] = immediate
        labels["productive_mask"][0, index] = outcome.resolved
        labels["productive_target"][0, index] = outcome.productive - immediate
    pairs = []
    for a, b in combinations(outcomes, 2):
        left, right = outcomes[a], outcomes[b]
        if (
            left.observed == right.observed == HORIZON
            and not (left.died or right.died)
            and left.breaks == right.breaks == 0
            and left.activated == right.activated
            and left.productive != right.productive
        ):
            pairs.append((a, b) if left.productive > right.productive else (b, a))
    if pairs:
        labels["pair_indices"] = np.array([pairs], dtype=np.int32)
        labels["pair_mask"] = np.ones((1, len(pairs)), dtype=bool)
    return labels


def collect_episode(controller, seed, law, roots, alternatives, stride):
    """Take branch labels without altering the root policy's actual trajectory."""
    game = MatchedEnv(seed, law, roots * stride + HORIZON)
    controller.reset()
    observation = game.public()
    rng = Random(f"qtris-root-options-v1/{seed}")
    for lock in range(roots * stride):
        before = controller.fork()
        decision, action, _ = timed_choice(controller, observation)
        if action is None:
            return
        if lock % stride == 0:
            position = before.collect(observation)
            available = list(range(int(position.inputs["mask"].sum())))
            rng.shuffle(available)
            available.sort(key=lambda i: position.candidates[i].keys != decision.keys)
            selected = available[:alternatives]
            if selected:
                outcomes = {
                    i: forced_outcome(game, before, position, position.candidates[i])
                    for i in selected
                }
                inactive = int(observation["b2b_combo_garbage"][0]) < 0
                yield (
                    lock,
                    position.inputs,
                    targets(position, outcomes, inactive),
                    outcomes,
                    game.trace_source,
                )
        result = game.play(action)
        if result.died:
            return
        observation = result.observation


def joint_bounds(records, groups):
    """One-sided simultaneous Hoeffding bounds across both rates and all groups."""
    alpha = 0.05 / (2 * len(groups))
    report = {}
    for group in groups:
        observations = records[group]
        n = len(observations)
        all_keeps_died = sum(keep for keep, _ in observations)
        break_deaths_upper = sum(spend for _, spend in observations)
        radius = sqrt(log(1 / alpha) / (2 * n)) if n else 1.0
        lower = max(0.0, all_keeps_died / n - radius) if n else 0.0
        upper = min(1.0, break_deaths_upper / n + radius) if n else 1.0
        report[group] = dict(
            roots=n,
            all_keeps_died=all_keeps_died,
            break_deaths_or_unresolved=break_deaths_upper,
            keep_lower=lower,
            break_upper=upper,
            qualified=lower > 0.10 and lower - upper > 0.05,
        )
    return report


def audit_episode(controller, seed, law, selected_lock):
    """Audit a preselected lock, allowing earlier forecast rescues in the same game."""
    game = MatchedEnv(seed, law, selected_lock + HORIZON + 1)
    observation = game.public()
    controller.reset()
    for lock in range(selected_lock + 1):
        before = controller.fork()
        chosen, action, _ = timed_choice(controller, observation)
        if action is None:
            break
        if lock == selected_lock and chosen.reason == "forecast_rescue":
            group = "pending" if observation["b2b_combo_garbage"][2] else "no_pending"
            position = before.collect(observation)
            by_key = {c.keys: c for c in position.candidates}
            if not position.coverage_complete or chosen.keys not in by_key:
                return group, (False, True)
            keepers = [c for c in position.candidates if not c.breaks]
            if not keepers:
                return group, (False, True)
            # One surviving or censored keep already makes the conjunction false.
            keep_death = all(
                forced_outcome(game, before, position, c).died for c in keepers
            )
            outcome = forced_outcome(game, before, position, by_key[chosen.keys])
            return group, (keep_death, outcome.died or not outcome.resolved)
        result = game.play(action)
        if result.died:
            break
        observation = result.observation
    return None
