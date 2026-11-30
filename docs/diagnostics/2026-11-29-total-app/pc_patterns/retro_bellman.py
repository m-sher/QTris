"""Solve a merged PC10 book as a finite public-observation decision process."""

import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import cache, lru_cache
from hashlib import sha256
import json
from math import isfinite, perm
from pathlib import Path
from random import Random
from time import perf_counter
from typing import NamedTuple

import numpy as np

from chain_frontier import offline
from retro_book import ALL, LOCKS, Action, bit, payable, revealed, score_lock
from retro_merge import MergedBook, check_public_queue
from template_route import replay


PIECE_UNITS = (0, *(1 << (5 * i) for i in range(7)))
COUNT_GUARDS = sum(unit << 4 for unit in PIECE_UNITS)


def inventory_profiles(book):
    """List terminal suffix piece counts for each physical node."""
    by_source = [set() for _ in book.nodes]
    for (source, kind, _), edges in book.edges.items():
        by_source[source].update(
            (target, PIECE_UNITS[kind]) for (target, _, _), _ in edges
        )
    profiles = [set() for _ in book.nodes]
    for node in range(len(book.nodes) - 1, -1, -1):
        if book.done((node,)):
            profiles[node].add(0)
        else:
            profiles[node].update(
                count + unit
                for target, unit in by_source[node]
                for count in profiles[target]
            )
    return profiles


def covers_inventory(profiles, known, deterministic):
    """Allow one surplus piece for hold at the endpoint."""
    if deterministic:
        return any(
            known & (31 * unit) and known - unit in profiles for unit in PIECE_UNITS[1:]
        )
    for profile in profiles:
        misses = COUNT_GUARDS ^ (((profile | COUNT_GUARDS) - known) & COUNT_GUARDS)
        if not misses:
            return True
        if not misses & (misses - 1):
            shift = misses.bit_length() - 5
            if ((known >> shift) & 31) - ((profile >> shift) & 31) == 1:
                return True
    return False


@cache
def reveal_sequences(mask, depth):
    if not depth:
        return (((), mask),)
    bag = mask or ALL
    return tuple(
        ((piece, *suffix), final)
        for piece in range(1, 8)
        if bag & bit(piece)
        for suffix, final in reveal_sequences(bag ^ bit(piece), depth - 1)
    )


def suffix_count(mask, length):
    count = 1
    size = mask.bit_count() or 7
    while length:
        consumed = min(size, length)
        count *= perm(size, consumed)
        length -= consumed
        size = 7
    return count


def remaining_pieces(depth, hold):
    locks = LOCKS - depth
    return locks + int(locks > 0 and hold == 0)


class Value(NamedTuple):
    completed: int = 0
    credit: int = 0
    targeted: int = 0


@dataclass(frozen=True)
class Policy:
    action: Action | None
    value: Value
    attempted_credit: int = 0
    attempted_locks: int = 0


@dataclass
class Budget:
    nodes: int
    deadline: float
    computed: int = 0
    cache_hits: int = 0
    actions: int = 0
    revealed_branches: int = 0
    inventory_rejects: int = 0

    def check(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError("Public Bellman time limit")


class Bellman:
    """Maximize completion count, successful credit, then qualifying completions."""

    def __init__(self, book, capacity=300_000, *, profit_first=False):
        self.book = book
        self.memo = OrderedDict()
        self.capacity = capacity
        self.profit_first = profit_first
        profiles = inventory_profiles(book) if isinstance(book, MergedBook) else None
        self.inventory = (
            lru_cache(maxsize=50_000)(
                lambda node, available, deterministic: covers_inventory(
                    profiles[node], available, deterministic
                )
            )
            if profiles is not None
            else None
        )

    def decide(
        self, states, preview, remainder, hold, bank, combo, target, *, nodes, seconds
    ):
        check_public_queue(preview, remainder, hold)
        (node,) = states
        relevant = remaining_pieces(self.book.nodes[node][0], hold)
        total = suffix_count(remainder, max(relevant - len(preview), 0))
        began = perf_counter()
        budget = Budget(nodes, began + seconds)
        policy = None
        stopped = None
        try:
            policy = self._solve(
                node, preview, remainder, hold, bank, combo, target, budget
            )
        except TimeoutError as exc:
            stopped = str(exc)
        details = dict(
            total_future_suffixes=total,
            stopped=stopped,
            computed=budget.computed,
            cache_hits=budget.cache_hits,
            actions=budget.actions,
            public_reveal_branches=budget.revealed_branches,
            inventory_rejects=budget.inventory_rejects,
            milliseconds=(perf_counter() - began) * 1000,
        )
        if policy is not None:
            value = policy.value
            if not 0 <= value.targeted <= value.completed <= total:
                raise RuntimeError("Invalid exact public counts")
            details.update(
                completed_suffixes=value.completed,
                target_suffixes=value.targeted,
                completion_probability=value.completed / total,
                target_probability=value.targeted / total,
                conditional_credit=value.credit / value.completed
                if value.completed
                else None,
                keys=policy.action.keys if policy.action else None,
            )
            if self.profit_first:
                details.update(
                    attempted_credit=policy.attempted_credit,
                    attempted_locks=policy.attempted_locks,
                )
        return policy, details

    def _solve(self, node, preview, remainder, hold, bank, combo, target, budget):
        budget.check()
        depth, _ = self.book.nodes[node]
        if self.book.done((node,)):
            return Policy(None, Value(1, 0, int(target <= 0)))
        relevant = remaining_pieces(depth, hold)
        preview = preview[:relevant]
        deterministic = len(preview) == relevant
        goal = 0 if deterministic else max(0, target)
        remainder = 0 if deterministic else remainder
        bank = min(4, bank)
        key = node, preview, remainder, hold, bank, combo, goal
        solution = self.memo.get(key)
        if solution is None:
            if self.inventory is not None:
                available = PIECE_UNITS[hold] + sum(
                    PIECE_UNITS[piece] for piece in preview
                )
                if not self.inventory(node, available, deterministic):
                    budget.inventory_rejects += 1
                    return Policy(None, Value())
            if budget.computed >= budget.nodes:
                raise TimeoutError("Public Bellman node limit")
            budget.computed += 1
            solution = self._plan(
                node, depth, preview, remainder, hold, bank, combo, goal, budget
            )
            budget.check()
            if self.capacity:
                self.memo[key] = solution
                if len(self.memo) > self.capacity:
                    self.memo.popitem(last=False)
        else:
            budget.cache_hits += 1
            self.memo.move_to_end(key)
        if deterministic and target > 0 and solution.value.credit < target:
            value = solution.value
            return Policy(
                solution.action,
                Value(value.completed, value.credit, 0),
                solution.attempted_credit,
                solution.attempted_locks,
            )
        return solution

    def _plan(self, node, depth, preview, remainder, hold, bank, combo, goal, budget):
        active = preview[0]
        preview0 = preview[1] if len(preview) > 1 else active
        best = Policy(None, Value())
        best_order = (best.value, 0, ())
        for action in self.book.choices((node,), active, preview0, hold):
            budget.actions += 1
            after_bank, after_combo, attack = score_lock(
                bank, combo, action.lines, action.base
            )
            gain = attack + payable(after_bank) - payable(bank)
            known_tail = preview[action.consumed :]
            needed = remaining_pieces(depth + 1, action.held)
            new_reveals = min(action.consumed, max(needed - len(known_tail), 0))
            completed = credit = targeted = attempted_credit = attempted_locks = 0
            branches = reveal_sequences(remainder, new_reveals)
            budget.revealed_branches += len(branches) if new_reveals else 0
            for revealed_pieces, after_mask in branches:
                child_preview = (*known_tail, *revealed_pieces)
                child = self._solve(
                    action.states[0],
                    child_preview,
                    after_mask,
                    action.held,
                    after_bank,
                    after_combo,
                    goal - gain,
                    budget,
                )
                completed += child.value.completed
                credit += child.value.credit + child.value.completed * gain
                targeted += child.value.targeted
                if self.profit_first:
                    mass = suffix_count(after_mask, max(needed - len(child_preview), 0))
                    attempted_credit += child.attempted_credit + mass * gain
                    attempted_locks += child.attempted_locks + mass
            value = Value(completed, credit, targeted)
            priority = (targeted, completed, credit) if self.profit_first else value
            order = priority, -len(action.keys), tuple(-key for key in action.keys)
            if order > best_order:
                best_order = order
                best = Policy(action, value, attempted_credit, attempted_locks)
        return best


def play(planner, raw, args):
    states = planner.book.roots
    draw = hold = attack = 0
    bank = combo = -1
    mask = revealed(0, raw[:6])
    decisions, events = [], []
    for lock in range(LOCKS):
        visible = raw[draw : draw + 6]
        decision, detail = planner.decide(
            states,
            visible,
            mask,
            hold,
            bank,
            combo,
            args.target - attack - payable(bank),
            nodes=args.nodes,
            seconds=min(args.seconds, args.deadline - perf_counter()),
        )
        decisions.append(detail)
        if decision is None or decision.action is None:
            break
        action = decision.action
        bank, combo, earned = score_lock(bank, combo, action.lines, action.base)
        attack += earned
        events.append(
            dict(
                stage="bellman",
                lock=lock + 1,
                active=visible[0],
                hold=hold,
                preview=visible[1:],
                remainder_mask=mask,
                keys=action.keys,
                effects=[bank, combo, action.lines, earned, 0],
                board=[0] * (40 - len(action.board)) + list(action.board),
            )
        )
        mask = revealed(mask, raw[draw + 6 : draw + 6 + action.consumed])
        draw += action.consumed
        hold, states = action.held, action.states
    completed = len(events) == LOCKS and planner.book.done(states)
    return dict(
        locks=len(events),
        complete=completed,
        bank=bank,
        held=hold,
        draw=draw,
        attack=attack,
        credit=attack + payable(bank) if completed else None,
        decisions=decisions,
        events=events,
    )


def evaluation_seeds(args, discovery):
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text())
        seeds = baseline["sampled_seeds"][: args.games]
        if len(set(seeds)) != args.games or any(seed in discovery for seed in seeds):
            raise ValueError(
                "Expected enough distinct baseline seeds outside discovery"
            )
        cold = baseline.get("results", {}).get("cold_reset", {}).get("games", [])
        return seeds, {game["seed"]: game for game in cold}
    random = Random(args.seed)
    seeds = []
    while len(seeds) < args.games:
        seed = random.randrange(1, 2147483647)
        if seed not in discovery and seed not in seeds:
            seeds.append(seed)
    return seeds, {}


def evaluate(args):
    began = perf_counter()
    args.deadline = began + args.budget_seconds
    encoded = args.book.read_bytes()
    payload = json.loads(encoded)
    discovery = set(payload["discovery_seeds"])
    seeds, prior = evaluation_seeds(args, discovery)
    if args.roots_only:
        seeds = seeds[: args.exact_roots]
    planner = Bellman(MergedBook(payload), args.cache)
    source = offline()
    _, rng = source.native_modules()
    rows = []
    first_decisions = []
    probabilities = []
    counts = Counter()
    for i, seed in enumerate(seeds):
        if perf_counter() >= args.deadline:
            break
        raw = tuple(
            map(
                int,
                source.piece_stream(rng, seed, 6 if args.roots_only else LOCKS + 12),
            )
        )
        initial = raw[:6]
        if args.roots_only:
            _, root = planner.decide(
                planner.book.roots,
                initial,
                revealed(0, initial),
                0,
                -1,
                -1,
                args.target,
                nodes=args.nodes,
                seconds=min(args.seconds, args.deadline - perf_counter()),
            )
            result = None
        else:
            result = play(planner, raw, args)
            root = result["decisions"][0]
        if i < args.exact_roots:
            first_decisions.append(
                dict(seed=seed, visible=initial, remainder=revealed(0, initial), **root)
            )
        if root["stopped"] is None:
            probabilities.append(
                (root["completion_probability"], root["target_probability"])
            )
            counts["resolved_roots"] += 1
        if result is None:
            print(
                seed,
                root.get("completion_probability"),
                root["computed"],
                root["stopped"],
                flush=True,
            )
            continue
        counts["resolved_root_actual_completions"] += (
            root["stopped"] is None and result["complete"]
        )
        counts["any_decision_limit"] += any(
            d["stopped"] is not None for d in result["decisions"]
        )
        counts["entered"] += result["locks"] > 0
        counts["completed"] += result["complete"]
        counts["completed_at_target"] += (
            result["complete"] and result["credit"] >= args.target
        )
        if args.verify and result["locks"]:
            replay(
                seed,
                dict(draw=0, hold=0, bank=-1, combo=-1, board=np.zeros(40, np.uint16)),
                result,
            )
            counts["real_key_replays"] += 1
        old = prior.get(seed)
        if old is not None:
            counts["old_public_completions"] += old["complete"]
            counts["old_public_at_target"] += (
                old["complete"] and old["credit"] >= args.target
            )
        rows.append(dict(seed=seed, **result))
        print(
            seed,
            result["locks"],
            root.get("completion_probability"),
            root["computed"],
            root["stopped"],
            flush=True,
        )
    return dict(
        book_sha256=sha256(encoded).hexdigest(),
        sampled_seeds=seeds[: len(first_decisions) if args.roots_only else len(rows)],
        requested_seeds=len(seeds),
        known_discovery_seeds=len(discovery),
        target=args.target,
        counts=dict(counts),
        model="Uniform unseen order within the compatible remainder and future seven-bags.",
        objective="Maximize causal completion probability, then successful credit, then target probability.",
        roots_only=args.roots_only,
        complexity=dict(
            reset_suffix_bound=840,
            arbitrary_empty_hold_suffix_bound=2520,
            occupied_hold_suffix_bound=840,
            maximum_new_reveals_per_lock=2,
        ),
        expected_resolved_root_completions=sum(p[0] for p in probabilities),
        expected_resolved_root_at_target=sum(p[1] for p in probabilities),
        node_limit=args.nodes,
        per_decision_seconds=args.seconds,
        cohort_budget_seconds=args.budget_seconds,
        cohort_seconds=perf_counter() - began,
        cache_capacity=args.cache,
        cached_states=len(planner.memo),
        merged_graph=planner.book.stats(),
        first_exact_roots=first_decisions,
        games=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--seed", type=int, default=61500)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--exact-roots", type=int, default=4)
    parser.add_argument("--roots-only", action="store_true")
    parser.add_argument("--target", type=int, default=12)
    parser.add_argument("--nodes", type=int, default=150_000)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--budget-seconds", type=float, default=100)
    parser.add_argument("--cache", type=int, default=300_000)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 0 <= args.exact_roots <= args.games
        or min(args.games, args.target, args.nodes, args.seconds) <= 0
        or args.cache < 0
        or not isfinite(args.seconds)
        or not isfinite(args.budget_seconds)
        or args.budget_seconds <= 0
        or (args.roots_only and not args.exact_roots)
    ):
        parser.error("Expected finite positive limits and a fresh output")
    result = evaluate(args)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
