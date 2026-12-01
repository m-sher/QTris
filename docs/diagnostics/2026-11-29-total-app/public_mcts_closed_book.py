"""Measure closed-book PC10 and attention-guided MCTS within one public decision budget."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from gzip import decompress
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from qtris.survival.controller import Decision, _BUDGET, _OUTPUT_RESERVE

sys.path.insert(0, str(Path(__file__).parent / "pc_patterns"))
from fallback_finish import FallbackFinish
from retro_bellman_anytime import NativeAnytime
from retro_book import ALL, LOCKS, Action, payable, score_lock
from retro_close import load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook
from retro_warm import PackedBook, load_library


COLS = 1 << np.arange(10, dtype=np.uint16)
OPENING_FORMAT = "qtris-public-reset-table-v1"
TARGET_REPAIR_MS = 45
TARGET_REPAIR_RESERVE_MS = 12


class OpeningTable:
    """Load exact completion-first actions for the six public reset pieces."""

    def __init__(self, path, book, book_sha, overlay_sha, *, transforms_sha=None):
        source = path.read_bytes()
        data = json.loads(decompress(source))
        self.sha256 = sha256(source).hexdigest()
        entries = data.get("entries")
        if (
            data.get("format") != OPENING_FORMAT
            or data.get("book_sha256") != book_sha
            or data.get("closure_sha256") != overlay_sha
            or data.get("transforms_sha256") != transforms_sha
            or data.get("target") != 0
            or not isinstance(entries, dict)
            or len(entries) != 5040
        ):
            raise ValueError("Opening table differs in graph identity or reset support")
        (root,) = book.roots
        self.entries = {}
        for key, entry in entries.items():
            if (
                len(key) != 6
                or len(set(key)) != 6
                or any(c not in "1234567" for c in key)
            ):
                raise ValueError("Opening table has an invalid public reset queue")
            visible = tuple(map(int, key))
            if entry is None:
                self.entries[visible] = None
                continue
            if not isinstance(entry, list) or len(entry) != 8:
                raise ValueError("Opening table has an invalid reset record")
            dest, lines, base, used_hold, keys, finished, mass, credit = entry
            if (
                any(
                    type(n) is not int
                    for n in (dest, lines, base, finished, mass, credit)
                )
                or type(used_hold) is not bool
                or not 0 <= dest < len(book.nodes)
                or book.nodes[dest][0] != 1
                or (lines, base) != (0, 0)
                or mass != 840
                or not 0 < finished <= mass
                or credit < 5 * finished
                or not isinstance(keys, list)
                or not keys
                or any(type(k) is not int for k in keys)
                or (keys[0] == 1) != used_hold
            ):
                raise ValueError(
                    "Opening table has an invalid reset action or forecast"
                )
            keys = tuple(keys)
            piece = visible[int(used_hold)]
            if ((dest, lines, base), keys) not in book.edges.get(
                (root, piece, used_hold), ()
            ):
                raise ValueError(
                    "Opening table action is not an exact edge in the bound graph"
                )
            action = Action(
                (dest,),
                book.nodes[dest][1],
                keys,
                visible[0] if used_hold else 0,
                1 + int(used_hold),
                lines,
                base,
            )
            self.entries[visible] = action, finished, mass, credit

    def remap(self, node_ids):
        for visible, entry in self.entries.items():
            if entry is not None:
                action, *forecast = entry
                states = tuple(node_ids[node] for node in action.states)
                self.entries[visible] = (replace(action, states=states), *forecast)

    def query(self, visible):
        entry = self.entries[visible]
        if entry is None:
            action, finished, mass, credit = None, 0, 840, 0
        else:
            action, finished, mass, credit = entry
        return action, dict(
            source="opening_table",
            stopped=None,
            completed_suffixes=finished,
            total_future_suffixes=mass,
            target_suffixes=finished,
            target_probability=finished / mass,
            failure_probability=1 - finished / mass,
            successful_credit=credit,
            conditional_credit=credit / finished if finished else None,
            keys=action.keys if action else None,
        )


def board_word(board):
    rows = (board != 0) @ COLS
    first = next((i for i, row in enumerate(rows) if row), len(rows))
    return tuple(map(int, rows[first:]))


def exact_action(position, action, proved_effect=None):
    """Return the admitted public outcome and its exact clear ledger."""
    observation = position.observation
    bank, combo = observation.b2b, observation.combo
    active, hold = observation.pieces[:2]
    if not 0 < len(action.keys) <= 15:
        return None
    swap = action.keys[0] == 1
    if (
        action.consumed != 1 + int(swap and not hold)
        or action.held != (active if swap else hold)
        or (swap and active == hold)
    ):
        return None
    if proved_effect is None:
        after_bank, after_combo, attack = score_lock(
            bank, combo, action.lines, action.base
        )
    else:
        after_bank, after_combo, lines, attack, died = proved_effect
        if died or lines != action.lines or after_bank < bank:
            return None
    possible = []
    for candidate in position.candidates:
        after = candidate.after
        if (
            candidate.is_hold == swap
            and candidate.is_keep
            and not candidate.possibly_dies
            and after.known.all()
            and candidate.attack_bounds == (attack, attack)
            and candidate.b2b_bounds == (after_bank, after_bank)
            and tuple(map(int, after.scalars[:3])) == (after_bank, after_combo, 0)
            and tuple(map(int, after.scalars[5:7])) == (action.lines, action.lines)
            and int(after.pieces[1]) == action.held
            and board_word(after.board) == action.board
        ):
            possible.append(candidate)
    if not possible:
        return None
    candidate = min(
        possible, key=lambda c: (c.keys != action.keys, len(c.keys), c.keys)
    )
    effect = [after_bank, after_combo, action.lines, attack, 0]
    return candidate, effect


@dataclass
class Attempt:
    number: int
    start_lock: int
    start_bank: int
    target: int
    mature: bool
    root_forecast: dict
    states: tuple
    board: tuple = ()
    hold: int = 0
    bank: int = -1
    combo: int = -1
    raw_prefix: tuple = ()
    attack: int = 0
    status: str = "active"
    proposals: list = field(default_factory=list)
    repair_start: int | None = None
    repair_target: int | None = None
    repair_moves: deque = field(default_factory=deque)
    salvage_start: int | None = None


class ClosedBookMCTS:
    """Reuse one exact public position for the book and its anytime MCTS fallback."""

    def __init__(
        self,
        fallback,
        packed,
        library,
        args,
        opening_table=None,
        repair=None,
        salvage_factory=None,
        hint_packed=None,
        finish_solver=None,
        pc5_book=None,
    ):
        self.fallback = fallback
        self.couple_public_bags = getattr(args, "couple_public_bags", False)
        if self.couple_public_bags:
            self.original_root_builder = fallback.root_builder
        self.packed = packed
        self.library = library
        self.args = args
        self.opening_table = opening_table
        self.repair = repair
        self.finish_solver = finish_solver
        self.pc5_book = pc5_book
        self.pc5 = None
        self.salvage_factory = salvage_factory
        self.salvage = None
        self.warm_surplus = None
        self.entry_utility = None
        self.hint_packed = hint_packed
        self.hint_planner = None
        self._salvage_context = ExitStack()
        self.planner = None

    def close(self):
        self._salvage_context.close()
        self.warm_surplus = self.salvage = self.entry_utility = self.hint_planner = None
        if self.planner is not None:
            self.planner.close()
            self.planner = None

    def reset(self):
        self.fallback.reset()
        self.close()
        if self.packed is not None:
            planner = NativePublic
            if getattr(self.args, "anytime_book", False):
                planner = NativeAnytime
            self.planner = planner(self.library, self.packed, self.args.cache_bits)
        if self.packed is not None and getattr(self.args, "warm_surplus_library", None):
            self.warm_surplus = self._salvage_context.enter_context(
                NativeAnytime(
                    load_library(self.args.warm_surplus_library),
                    self.packed,
                    self.args.cache_bits,
                )
            )
        if self.hint_packed is not None:
            self.hint_planner = self._salvage_context.enter_context(
                NativePublic(self.library, self.hint_packed, self.args.cache_bits)
            )
        if self.salvage_factory is not None:
            self.salvage = self._salvage_context.enter_context(self.salvage_factory())
            bonus = getattr(self.args, "warm_entry_bonus", None)
            if bonus is not None:
                self.entry_utility = self._salvage_context.enter_context(
                    self.salvage_factory(bonus=bonus)
                )
        self.attempt = None
        self.attempts = []
        self.queries = []
        self.prefetches = []
        self.repairs = []
        self.target_repairs = []
        self.salvages = []
        self.finish = None
        self.pc5 = None
        if self.pc5_book is not None:
            from certified_pc5 import CertifiedPC5

            self.pc5 = CertifiedPC5(self.pc5_book)
        finish_solver = self.finish_solver or self.repair
        if finish_solver is not None and getattr(self.args, "fallback_finish", False):
            self.finish = FallbackFinish(
                finish_solver, polish=getattr(self.args, "polish_finish", False)
            )
        self.visible_survival = None
        if getattr(self.args, "visible_survival_library", None):
            from qtris.survival.visible_rescue import VisibleSurvival

            self.visible_survival = VisibleSurvival(
                self.args.visible_survival_library,
                self.fallback.max_holes,
                cap=self.args.steps,
            )
        self.reasons = []
        self.full_leaf_turns = []
        self.high_stack_protection = None
        self.high_stack_exclusions = []
        if getattr(self.args, "protect_high_stack", False):
            from qtris.survival.high_stack_protection import excluded_actions

            self.high_stack_protection = excluded_actions
        self.counts = Counter()
        self.last_completed_simulations = 0

    def _release(self, reason):
        self.counts[reason] += 1
        if self.attempt is not None:
            self.attempt.status = reason
            self.attempt = None

    def _advance(self, attempt, action, match, visible, lock, *, complete, reason):
        candidate, effect = match
        attempt.states = action.states
        attempt.board = action.board
        attempt.hold = action.held
        attempt.raw_prefix = visible[action.consumed :]
        attempt.bank, attempt.combo = effect[:2]
        attempt.attack += effect[3]
        attempt.proposals.append(
            (lock, candidate.keys, effect, action.board, action.held)
        )
        if complete:
            if len(attempt.proposals) != LOCKS or action.board:
                raise RuntimeError("Cycle exit differs from its ten-lock empty goal")
            attempt.status = "completed"
            self.attempt = None
        return candidate, reason, action, effect

    def _follow_repair(self, position, visible, lock, deadline, *, release=True):
        attempt = self.attempt
        active, hold, action, effect = attempt.repair_moves[0]
        if (active, hold) != position.observation.pieces[:2]:
            if release:
                self._release("repair_public_supply_changed")
            return None
        match = exact_action(position, action, effect)
        if match is None or perf_counter() >= deadline:
            if release:
                self._release(
                    "repair_no_exact_lock" if match is None else "repair_deadline"
                )
            return None
        attempt.repair_moves.popleft()
        return self._advance(
            attempt,
            action,
            match,
            visible,
            lock,
            complete=not attempt.repair_moves,
            reason="pc_target_repair" if attempt.repair_target else "pc_repair",
        )

    def _try_repair(self, position, visible, lock, deadline, *, target=0, graph=None):
        attempt = self.attempt
        observation = position.observation
        hold = observation.pieces[1]
        if (
            self.repair is None
            or attempt is None
            or not hold
            or self.packed.book.nodes[attempt.states[0]][0] != 4
            or len(attempt.proposals) != 4
            or perf_counter() >= deadline
        ):
            return None
        result = self.repair.solve(
            position.features.board,
            visible,
            hold,
            observation.b2b,
            observation.combo,
            locks=6,
            deadline=deadline,
            min_credit=target,
            max_nodes=1_000_000,
        )
        plan = result.plan
        receipt = dict(
            lock=lock,
            attempt=attempt.number,
            sunk_locks=len(attempt.proposals),
            status=result.status,
            milliseconds=result.milliseconds,
            nodes=result.nodes,
            best_credit=result.best_credit,
            proof_credit=plan.credit if plan else None,
            admitted=False,
        )
        if target:
            receipt.update(
                remaining_target=target,
                graph_completes=bool(graph["completed_suffixes"]),
                graph_credit=graph["successful_credit"],
            )
            self.target_repairs.append(receipt)
        else:
            self.repairs.append(receipt)
        if plan is None:
            return None
        if perf_counter() >= deadline:
            receipt["rejected_by"] = "deadline"
            return None
        if len(plan.steps) != 6 or any(plan.steps[-1].board):
            raise RuntimeError("Native repair returned an invalid six-lock finish")
        staged = deque()
        bank = observation.b2b
        generated = 0
        for active, step in zip(visible, plan.steps, strict=True):
            keys = tuple(step.keys)
            rows = tuple(step.board)
            if (
                len(rows) != 40
                or not 0 < len(keys) <= 15
                or keys[-1] != 10
                or keys.count(10) != 1
                or step.bank < bank
                or (keys[0] == 1 and active == hold)
                or step.hold != (active if keys[0] == 1 else hold)
            ):
                raise RuntimeError("Native repair returned an invalid public lock")
            first = next((i for i, row in enumerate(rows) if row), 40)
            action = Action((), rows[first:], keys, step.hold, 1, step.lines, 0)
            effect = [step.bank, step.combo, step.lines, step.attack, 0]
            staged.append((active, hold, action, effect))
            hold, bank = step.hold, step.bank
            generated += step.attack
        if plan.credit < target or plan.credit != generated + payable(bank) - payable(
            observation.b2b
        ):
            raise RuntimeError(
                "Native repair credit differs from its exact lock ledger"
            )
        attempt.repair_start = lock
        attempt.repair_target = target or None
        attempt.repair_moves = staged
        chosen = self._follow_repair(
            position, visible, lock, deadline, release=not target
        )
        receipt["admitted"] = chosen is not None
        if target and chosen is None:
            receipt["rejected_by"] = "first_lock_deadline_or_exact_admission"
            attempt.repair_start = attempt.repair_target = None
            attempt.repair_moves.clear()
        return chosen

    def _choose_salvage(self, position, visible, lock, deadline):
        attempt = self.attempt
        observation = position.observation
        if perf_counter() >= deadline:
            self._release("salvage_deadline")
            return None
        action, forecast = self.salvage.decide(
            attempt.states,
            visible,
            position.bag_remainders[0],
            observation.pieces[1],
            observation.b2b,
            observation.combo,
            deadline=deadline,
            nodes=self.args.nodes,
        )
        receipt = dict(
            lock=lock,
            attempt=attempt.number,
            node=attempt.states[0],
            entering=attempt.salvage_start is None,
            admitted=False,
            **forecast,
        )
        self.salvages.append(receipt)
        if forecast["stopped"]:
            self._release(f"salvage_{forecast['stopped']}")
            return None
        if action is None or forecast.get("expected_utility", 0) <= 0:
            self._release("salvage_handoff")
            return None
        if forecast["completed_suffixes"] or self.packed.book.done(action.states):
            self._release("salvage_contradicted_no_completion")
            return None
        match = exact_action(position, action)
        if match is None or perf_counter() >= deadline:
            self._release(
                "salvage_no_exact_lock" if match is None else "salvage_deadline"
            )
            return None
        if attempt.salvage_start is None:
            attempt.salvage_start = lock
        receipt["admitted"] = True
        return self._advance(
            attempt,
            action,
            match,
            visible,
            lock,
            complete=False,
            reason="pc_book_salvage",
        )

    def _book_query(
        self, states, visible, remainder, hold, bank, combo, target, *, entry, deadline
    ):
        search_end = (
            deadline - 0.004 if getattr(self.args, "anytime_book", False) else deadline
        )
        options = dict(deadline=search_end, nodes=self.args.nodes)
        context = (states, visible, remainder, hold, bank, combo)
        if self.warm_surplus is not None and (
            (entry and bank >= 4) or (not entry and self.attempt.mature)
        ):
            action, forecast = self.warm_surplus.decide(
                *context, target + 20, **options
            )
            forecast["source"] = "completion_surplus"
        elif entry and bank >= 4 and self.entry_utility is not None:
            action, forecast = self.entry_utility.decide(*context, **options)
            forecast["source"] = "stopping_utility_entry"
        else:
            hint = None
            if entry and bank >= 4 and self.hint_planner is not None:
                cutoff = min(search_end, perf_counter() + self.args.hint_ms / 1000)
                preferred, hint = self.hint_planner.decide(
                    self.hint_packed.book.roots,
                    visible,
                    remainder,
                    hold,
                    bank,
                    combo,
                    target,
                    deadline=cutoff,
                    nodes=self.args.nodes,
                )
                options["preferred"] = preferred
            action, forecast = self.planner.decide(*context, target, **options)
            forecast["source"] = "native"
            if hint is not None:
                forecast["hint_ms"] = hint["milliseconds"]
                forecast["hint_stopped"] = hint["stopped"]
        return action, forecast

    def _plan(self, position, lock, deadline):
        observation = position.observation
        active, hold, *preview = observation.pieces
        visible = (active, *preview)
        bank, combo = observation.b2b, observation.combo
        attempt = self.attempt
        if (
            observation.pending
            or not position.coverage_complete
            or not position.features.known.all()
            or len(position.bag_remainders) != 1
            or combo > 100
        ):
            if attempt is not None:
                self._release("public_state_unavailable")
            return None
        board = board_word(position.features.board)
        if attempt is None:
            short = self.args.steps is not None and self.args.steps - lock + 1 < LOCKS
            if board or short:
                return None
            mature = bank >= 4
            target = getattr(self.args, "warm_credit_target", 12) if mature else 0
            remainder_target = target
            states = self.packed.book.roots
        else:
            if (
                board != attempt.board
                or (
                    attempt.repair_start is None
                    and board != self.packed.book.nodes[attempt.states[0]][1]
                )
                or (hold, bank, combo) != (attempt.hold, attempt.bank, attempt.combo)
                or visible[: len(attempt.raw_prefix)] != attempt.raw_prefix
            ):
                self._release("off_book_observation")
                return None
            mature, target = attempt.mature, attempt.target
            if attempt.repair_start is not None:
                return self._follow_repair(position, visible, lock, deadline)
            if attempt.salvage_start is not None:
                return self._choose_salvage(position, visible, lock, deadline)
            remainder_target = (
                target - attempt.attack - payable(bank) + payable(attempt.start_bank)
            )
            states = attempt.states
        remainder = position.bag_remainders[0]
        query_started = perf_counter()
        if (
            self.opening_table is not None
            and lock == 1
            and attempt is None
            and not board
            and not hold
            and bank == combo == -1
            and len(set(visible)) == 6
            and remainder == ALL ^ sum(1 << (piece - 1) for piece in visible)
        ):
            action, forecast = self.opening_table.query(visible)
            forecast["milliseconds"] = (perf_counter() - query_started) * 1000
        else:
            action, forecast = self._book_query(
                states,
                visible,
                remainder,
                hold,
                bank,
                combo,
                remainder_target,
                deadline=deadline,
                entry=attempt is None,
            )
        self.queries.append(
            dict(
                lock=lock,
                entering=attempt is None,
                mature=mature,
                target=target,
                **forecast,
            )
        )
        if attempt is None and mature and self.pc5 is not None:
            short = self.pc5.start(
                position, lock, forecast, deadline, exact_action, board_word
            )
            if short is not None:
                return short
        if (
            getattr(self.args, "target_repair", False)
            and attempt is not None
            and mature
            and len(attempt.proposals) == 4
            and remainder_target > 0
            and forecast.get("stopped") is None
            and not forecast.get("partial")
            and forecast.get("total_future_suffixes") == 1
            and forecast.get("target_suffixes") == 0
        ):
            cutoff = min(
                perf_counter() + TARGET_REPAIR_MS / 1000,
                deadline - TARGET_REPAIR_RESERVE_MS / 1000,
            )
            repaired = self._try_repair(
                position, visible, lock, cutoff, target=remainder_target, graph=forecast
            )
            if repaired is not None:
                return repaired
        if action is None or not forecast.get("completed_suffixes"):
            if (
                attempt is not None
                and action is None
                and forecast.get("stopped") is None
                and forecast.get("completed_suffixes") == 0
            ):
                if self.repair is not None:
                    repaired = self._try_repair(position, visible, lock, deadline)
                    if repaired is not None or self.attempt is None:
                        return repaired
                if self.salvage is not None:
                    return self._choose_salvage(position, visible, lock, deadline)
            self._release(forecast.get("stopped") or "no_completion")
            return None
        if (
            attempt is None
            and target
            and forecast["source"]
            not in ("stopping_utility_entry", "completion_surplus")
            and not forecast["target_suffixes"]
        ):
            self._release("no_warm_target")
            return None
        match = exact_action(position, action)
        if match is None:
            self._release("no_exact_public_lock")
            return None
        if perf_counter() >= deadline:
            self._release("deadline")
            return None
        candidate, effect = match
        if attempt is None:
            attempt = Attempt(
                len(self.attempts) + 1, lock, bank, target, mature, forecast, states
            )
            self.attempt = attempt
            self.attempts.append(attempt)
        reason = "pc_book_warm" if mature else "pc_book_cold"
        return self._advance(
            attempt,
            action,
            (candidate, effect),
            visible,
            lock,
            complete=self.packed.book.done(action.states),
            reason=reason,
        )

    def _prefetch(self, position, action, effect, lock, started, original_deadline):
        if not getattr(self.args, "prefetch_forced_exit", False):
            return
        observation = position.observation
        active, hold, *preview = observation.pieces
        bank, combo = effect[:2]
        short = self.args.steps is not None and self.args.steps - lock < LOCKS
        if (
            not self.packed.book.done(action.states)
            or action.board
            or action.consumed != 1
            or bank < 4
            or not hold
            or observation.pending
            or not position.features.known.all()
            or len(position.bag_remainders) != 1
            or short
        ):
            return
        (remainder,) = position.bag_remainders
        if remainder.bit_count() != 1:
            return
        visible = (active, *preview)
        next_visible = (*visible[1:], remainder.bit_length())
        target = getattr(self.args, "warm_credit_target", 12)
        deadline = min(started + 0.070, original_deadline - _OUTPUT_RESERVE)
        began = perf_counter()
        if began >= deadline:
            self.prefetches.append(
                dict(
                    lock=lock,
                    target=target,
                    mature=True,
                    budget_ms=0.0,
                    spent_ms=0.0,
                    stopped="deadline",
                )
            )
            return
        _, forecast = self._book_query(
            self.packed.book.roots,
            next_visible,
            0,
            action.held,
            bank,
            combo,
            target,
            deadline=deadline,
            entry=True,
        )
        self.prefetches.append(
            dict(
                lock=lock,
                target=target,
                mature=True,
                budget_ms=1000 * (deadline - began),
                spent_ms=1000 * (perf_counter() - began),
                **forecast,
            )
        )

    def decide(self, observation):
        started = perf_counter()
        absolute = started + min(
            self.args.decision_ms / 1000, _BUDGET - _OUTPUT_RESERVE
        )
        original = min(absolute, started + self.fallback.search_budget)
        position = self.fallback.collect(observation, deadline=original)
        plan_started = perf_counter()
        lock = len(self.reasons) + 1
        if self.couple_public_bags:
            from public_bag_coupling import builder, opening_world

            if lock == 1:
                self.sampled_world = opening_world(position.observation.pieces)
            self.fallback.root_builder = builder(
                self.original_root_builder, position, self.sampled_world, lock
            )
        choice = None
        book_checked = self.planner is not None and (
            self.attempt is not None or not position.observation.board.any()
        )
        deadline = min(absolute, started + self.args.planner_ms / 1000)
        if self.visible_survival is not None:
            choice = self.visible_survival.decide(position, lock, deadline)
        if choice is None and self.pc5 is not None:
            choice = self.pc5.follow(position, deadline, exact_action, board_word)
        if choice is None and book_checked:
            choice = self._plan(position, lock, deadline)
        if choice is None and self.finish is not None:
            remaining = 6 if self.args.steps is None else self.args.steps - lock + 1
            finish_ms = getattr(self.args, "finish_ms", 8)
            finish_deadline = min(absolute, original, perf_counter() + finish_ms / 1000)
            choice = self.finish.choose(
                position, lock, remaining, finish_deadline, exact_action, board_word
            )
        if choice is not None:
            candidate, reason, action, effect = choice
            self.fallback.commit(position, candidate)
            if reason in {"pc_book_cold", "pc_book_warm"}:
                self._prefetch(position, action, effect, lock, started, original)
            elapsed = perf_counter() - started
            decision = Decision(
                candidate,
                reason,
                elapsed * 1000,
                position.coverage_complete,
                elapsed > _BUDGET,
                False,
                False,
            )
            self.last_completed_simulations = 0
        else:
            book_elapsed = perf_counter() - plan_started if book_checked else 0
            deadline = min(absolute, original + book_elapsed)
            options = {}
            if self.high_stack_protection is not None:
                began = perf_counter()
                excluded = self.high_stack_protection(
                    position,
                    self.fallback._holes.count_holes,
                    min(deadline, began + 0.003),
                )
                if excluded:
                    options["excluded_keys"] = excluded
                    self.high_stack_exclusions.append(
                        dict(
                            lock=lock, keys=excluded, ms=1000 * (perf_counter() - began)
                        )
                    )
            decision = self.fallback.decide_from_position(
                position, started=started, deadline=deadline, **options
            )
            self.last_completed_simulations = self.fallback.last_completed_simulations
            if getattr(self.args, "full_leaf_worlds", None):
                self.full_leaf_turns.append(
                    dict(lock=lock, **self.fallback.last_full_leaf_search)
                )
        self.reasons.append(decision.reason)
        return decision

    def report(self, trace):
        """Check emitted proposals against played locks and record complete or failed attempts."""
        attempts = []
        for attempt in self.attempts:
            played = []
            for lock, keys, effect, board, hold in attempt.proposals:
                if lock > len(trace):
                    break
                event = trace[lock - 1]
                if (
                    event["keys"][: len(keys)] != list(keys)
                    or any(k != 11 for k in event["keys"][len(keys) :])
                    or event["effect"] != effect
                    or event["board"] != [0] * (40 - len(board)) + list(board)
                    or event["pieces_after"][1] != hold
                ):
                    raise RuntimeError(
                        "Actual public book lock differs from exact admission"
                    )
                played.append(event)
            attack = sum(event["effect"][3] for event in played)
            end_bank = played[-1]["effect"][0] if played else attempt.start_bank
            credit = attack + payable(end_bank) - payable(attempt.start_bank)
            complete = attempt.status == "completed" and len(played) == LOCKS
            repair_locks = (
                max(0, attempt.start_lock + len(played) - attempt.repair_start)
                if attempt.repair_start is not None
                else 0
            )
            repair_generated = (
                sum(event["effect"][3] for event in played[-repair_locks:])
                if repair_locks
                else 0
            )
            salvage_locks = (
                max(0, attempt.start_lock + len(played) - attempt.salvage_start)
                if attempt.salvage_start is not None
                else 0
            )
            salvage_generated = 0
            salvage_payable = 0
            if salvage_locks:
                before_salvage = len(played) - salvage_locks
                incoming = (
                    played[before_salvage - 1]["effect"][0]
                    if before_salvage
                    else attempt.start_bank
                )
                salvage_generated = sum(
                    event["effect"][3] for event in played[before_salvage:]
                )
                salvage_payable = payable(end_bank) - payable(incoming)
            status = (
                attempt.status if len(played) == len(attempt.proposals) else "unplayed"
            )
            if status == "active":
                status = "episode_end"
            attempts.append(
                dict(
                    number=attempt.number,
                    start_lock=attempt.start_lock,
                    start_bank=attempt.start_bank,
                    target=attempt.target,
                    mature=attempt.mature,
                    locks=len(played),
                    attack=attack,
                    end_bank=end_bank,
                    net_credit=credit,
                    completed=complete,
                    target_met=complete and credit >= attempt.target,
                    repair_locks=repair_locks,
                    repair_generated=repair_generated,
                    repair_completed=bool(complete and repair_locks),
                    salvage_locks=salvage_locks,
                    salvage_generated=salvage_generated,
                    salvage_payable_delta=salvage_payable,
                    salvage_excess=salvage_generated + salvage_payable - salvage_locks,
                    status=status,
                    first_forecast=attempt.root_forecast,
                )
            )
        for event, reason in zip(trace, self.reasons):
            event["decision_reason"] = reason
        result = dict(
            attempts=attempts,
            queries=self.queries,
            prefetches=self.prefetches,
            repairs=self.repairs,
            salvages=self.salvages,
            fallback_finishes=self.finish.events if self.finish else [],
            abstentions=dict(self.counts),
            completed=sum(attempt["completed"] for attempt in attempts),
            completed_repairs=sum(attempt["repair_completed"] for attempt in attempts),
            salvage_locks=sum(attempt["salvage_locks"] for attempt in attempts),
            played_locks=sum(attempt["locks"] for attempt in attempts),
        )
        if self.pc5 is not None:
            result["certified_pc5"] = self.pc5.report(trace)
        if self.visible_survival is not None:
            result["visible_survival_queries"] = self.visible_survival.events
        if getattr(self.args, "protect_high_stack", False):
            result["high_stack_exclusions"] = self.high_stack_exclusions
        if getattr(self.args, "full_leaf_worlds", None):
            result["full_leaf_turns"] = self.full_leaf_turns
        if getattr(self.args, "target_repair", False):
            targets = {
                receipt["attempt"]: receipt
                for receipt in self.target_repairs
                if receipt["admitted"]
            }
            for attempt in attempts:
                if attempt["number"] in targets:
                    attempt["target_repair_completed"] = attempt["target_met"]
            result["target_repairs"] = self.target_repairs
            result["completed_target_repairs"] = sum(
                attempt.get("target_repair_completed", False) for attempt in attempts
            )
        return result


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.survival.public_mcts import (
        DEADLINE_MS,
        PublicMCTSController,
        anytime_from_fixed,
        freeze_warm_heap,
    )
    from qtris.training.attack_risk import resolve_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "book", "overlay", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=361700)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--sims", type=int, default=128)
    parser.add_argument("--leaves", type=int, default=8)
    parser.add_argument(
        "--worlds",
        type=int,
        choices=(1, 2),
        default=1,
        help="Independent public bag determinizations sharing MCTS simulations and leaves.",
    )
    parser.add_argument(
        "--full-leaf-worlds",
        type=int,
        choices=range(2, 9),
        help="Batch independent public worlds with 16 leaves in each complete round.",
    )
    parser.add_argument(
        "--root-halving-candidates",
        type=int,
        default=0,
        help="Focus root search by halving a set of this many exact public placements.",
    )
    parser.add_argument("--device", choices=("CPU", "GPU"), default="GPU")
    parser.add_argument("--decision-ms", type=float, default=94)
    parser.add_argument("--planner-ms", type=float, default=82)
    parser.add_argument("--fallback-ms", type=float, default=72)
    parser.add_argument(
        "--pressure-chance",
        type=float,
        default=0.0,
        help="Probability of one incoming 1–4-row event per lock.",
    )
    parser.add_argument("--search-pending-packets", action="store_true")
    parser.add_argument(
        "--protect-high-stack",
        action="store_true",
        help="Exclude large avoidable hole increases from preserving zero-garbage fallback actions.",
    )
    parser.add_argument("--complete-root-t-spins", action="store_true")
    parser.add_argument(
        "--paired-root-t-spins",
        action="store_true",
        help="Compare root T-spin completion with the same book on alternating seed pairs.",
    )
    parser.add_argument(
        "--visible-survival-library",
        type=Path,
        help="Prove a necessary six-lock B2B rescue over the known zero-garbage queue.",
    )
    parser.add_argument(
        "--warm-surplus-library",
        type=Path,
        help="Use the completed-cycle surplus objective on mature entries and continuations.",
    )
    parser.add_argument(
        "--couple-public-bags",
        action="store_true",
        help="Retain the sampled public bag order across fallback decisions.",
    )
    parser.add_argument("--nodes", type=int, default=750_000)
    parser.add_argument("--cache-bits", type=int, default=19)
    parser.add_argument("--pc-prior-bonus", type=float, default=0.0)
    tables = parser.add_mutually_exclusive_group()
    tables.add_argument("--opening-table", type=Path)
    tables.add_argument("--expanded-opening-table", type=Path)
    parser.add_argument(
        "--certified-pc5-book",
        type=Path,
        help="Take a certified mature PC5 when its credit beats the exact PC10 forecast.",
    )
    parser.add_argument(
        "--visit-calibration",
        type=Path,
        help="Scale root logits by the fitted visit temperature's inverse.",
    )
    parser.add_argument(
        "--search-geometry-prior",
        type=Path,
        help="Rank exact root outcomes with a geometry correction trained on hybrid MCTS choices.",
    )
    parser.add_argument(
        "--static-pc-leaf",
        type=Path,
        help="Use a bounded static cover to value public low boards during MCTS.",
    )
    parser.add_argument(
        "--hybrid-leaf-value",
        type=Path,
        help="Correct the search value with fitted public hybrid returns.",
    )
    parser.add_argument(
        "--hint-ms",
        type=float,
        default=0,
        help="Time for a closed-graph warm root move to order the enlarged graph.",
    )
    parser.add_argument(
        "--anytime-book",
        action="store_true",
        help="Use a fully evaluated feasible root edge if the enhanced solver reaches its budget.",
    )
    parser.add_argument(
        "--fallback-return-prior",
        type=Path,
        help="Score equal-stock MCTS afterstates by fitted probability of an empty return.",
    )
    graph_extension = parser.add_mutually_exclusive_group()
    graph_extension.add_argument(
        "--prefix-overlay",
        type=Path,
        help="Extend the closed graph with verified retilings of its unscored opening boards.",
    )
    graph_extension.add_argument(
        "--boundary-overlay",
        type=Path,
        help="Extend the closed graph with verified cross-boundary PC10 retilings.",
    )
    parser.add_argument(
        "--repair-library",
        type=Path,
        help="Use the native public six-lock repair after a proved depth-four failure.",
    )
    parser.add_argument(
        "--target-repair",
        action="store_true",
        help="Try a six-lock target-credit repair when an exact mature graph query proves the target unreachable.",
    )
    parser.add_argument(
        "--salvage-library",
        type=Path,
        help="Earn positive public stopping utility after a proved book failure.",
    )
    parser.add_argument(
        "--warm-credit-target",
        type=int,
        default=12,
        help="Mature-bank PC10 net-credit target, or zero for completion first.",
    )
    parser.add_argument(
        "--prefetch-forced-exit",
        action="store_true",
        help="Warm the memo before a publicly determined mature book exit.",
    )
    parser.add_argument(
        "--fallback-finish",
        action="store_true",
        help="Look for a public 1–6 lock finish during MCTS fallback.",
    )
    parser.add_argument(
        "--guided-finish-library",
        type=Path,
        help="Use a static-tiling guide for short fallback finishes.",
    )
    parser.add_argument(
        "--warm-entry-bonus",
        type=float,
        help="Choose the first warm placement by expected stopping utility with this completion bonus.",
    )
    parser.add_argument(
        "--finish-ms",
        type=float,
        default=8,
        help="Maximum milliseconds for a short fallback finish within the decision clock.",
    )
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if (
        (
            args.fallback_finish
            and not (args.repair_library or args.guided_finish_library)
        )
        or (args.guided_finish_library and not args.fallback_finish)
        or (
            args.target_repair
            and (not args.repair_library or not args.warm_credit_target)
        )
        or (
            args.warm_entry_bonus is not None
            and (
                not args.salvage_library
                or not 0 <= args.warm_entry_bonus <= 100
                or round(args.warm_entry_bonus, 3) != args.warm_entry_bonus
            )
        )
        or not 0 <= args.hint_ms < args.planner_ms
        or (args.hint_ms and not (args.anytime_book and args.prefix_overlay))
        or not 0 < args.finish_ms <= args.fallback_ms
        or args.output.exists()
        or args.count < 1
        or args.steps < LOCKS
        or args.sims % args.worlds
        or args.leaves % args.worlds
        or (
            args.full_leaf_worlds
            and (args.worlds != 1 or args.leaves != 16 or not args.sims)
        )
        or (
            args.root_halving_candidates
            and (
                not 2 <= args.root_halving_candidates <= 128
                or args.sims < 2
                or args.worlds != 1
                or args.full_leaf_worlds
            )
        )
        or args.sims < 0
        or (args.paired_root_t_spins and (args.paired or args.complete_root_t_spins))
        or not 1 <= args.leaves <= 16
        or args.nodes < 1
        or not 10 <= args.cache_bits <= 24
        or not 0 < args.planner_ms < args.decision_ms <= 97
        or not 0 < args.fallback_ms <= args.decision_ms
        or (
            args.warm_surplus_library
            and (
                not args.anytime_book
                or args.warm_credit_target != 12
                or args.warm_entry_bonus is not None
            )
        )
        or (
            args.couple_public_bags
            and (args.worlds != 1 or args.full_leaf_worlds or args.pressure_chance)
        )
        or (args.visible_survival_library and args.pressure_chance)
        or (args.protect_high_stack and args.pressure_chance)
        or not 0 <= args.pressure_chance <= 1
        or args.search_pending_packets
        and not args.pressure_chance
        or not 0 <= args.warm_credit_target <= 63
        or not isfinite(args.pc_prior_bonus)
        or args.pc_prior_bonus < 0
    ):
        parser.error(
            "Expected positive limits and a fresh output with reserved serialization time"
        )
    seeds = (
        args.seeds
        if args.seeds is not None
        else list(range(args.seed, args.seed + args.count))
    )
    if len(set(seeds)) != len(seeds) or min(seeds) < 1 or max(seeds) >= 2**31 - 1:
        parser.error("Expected distinct valid reset seeds")
    source = args.book.read_bytes()
    data = json.loads(source)
    discovery = set(data.get("discovery_seeds", ())) | set(
        data.get("capture", {}).get("discovery_seeds", ())
    )
    if discovery.intersection(seeds):
        parser.error("Requested seeds overlap book discovery")
    book_sha = sha256(source).hexdigest()
    book = MergedBook(data)
    load_overlay(book, args.overlay, book_sha)
    overlay_sha = digest(args.overlay)
    opening = (
        OpeningTable(args.opening_table, book, book_sha, overlay_sha)
        if args.opening_table
        else None
    )
    hint_packed = None
    if args.hint_ms:
        small = MergedBook(data)
        load_overlay(small, args.overlay, book_sha)
        hint_packed = PackedBook(small)
    if args.prefix_overlay:
        from retro_prefix_cover import load_prefix

        remap = load_prefix(book, args.prefix_overlay, book_sha, overlay_sha)
    elif args.boundary_overlay:
        from retro_transforms import load_transforms

        original_nodes = book.nodes
        load_transforms(book, args.boundary_overlay, book_sha, overlay_sha)
        ids = {node: i for i, node in enumerate(book.nodes)}
        remap = [ids[node] for node in original_nodes]
    if opening and (args.prefix_overlay or args.boundary_overlay):
        opening.remap(remap)
    if args.expanded_opening_table:
        if not args.boundary_overlay:
            parser.error("--expanded-opening-table requires --boundary-overlay")
        opening = OpeningTable(
            args.expanded_opening_table,
            book,
            book_sha,
            overlay_sha,
            transforms_sha=digest(args.boundary_overlay),
        )
    packed = PackedBook(book)
    library = load_library(args.library)
    repair_factory = None
    if args.repair_library:
        from column_pc_repair import ColumnPC

        repair_factory = ColumnPC
    guided_finish = None
    pc5_book = None
    if args.certified_pc5_book:
        from empty_pc5 import Book

        pc5_book = Book.load(args.certified_pc5_book)
    if args.guided_finish_library:
        from retro_guided_finish import GuidedColumnPC

        guided_finish = GuidedColumnPC(args.guided_finish_library)
    salvage_factory = None
    if args.salvage_library:
        from retro_utility import NativeUtility, load_utility

        salvage_factory = partial(
            NativeUtility,
            load_utility(args.salvage_library),
            packed,
            rate=1,
            bonus=0,
            cache_bits=args.cache_bits,
        )
    prior = None
    if args.search_geometry_prior:
        from search_geometry_prior import SearchGeometryPrior

        if args.fallback_return_prior:
            parser.error("Choose one public root prior")
        artifact = json.loads(args.search_geometry_prior.read_bytes())
        fit_seeds = set(artifact["train_seeds"]) | set(artifact["validation_seeds"])
        if fit_seeds.intersection(seeds) or artifact[
            "checkpoint_sha256"
        ] != checkpoint_hashes(resolve_checkpoint(args.checkpoint)):
            parser.error(
                "Geometry prior requires a matching parent and disjoint evaluation seeds"
            )
        prior = SearchGeometryPrior(artifact)
    if args.fallback_return_prior:
        from fallback_return_prior import ReturnPrior

        artifact = json.loads(args.fallback_return_prior.read_bytes())
        if set(artifact["train_seeds"]).intersection(seeds):
            parser.error("Evaluation seeds overlap return-prior fitting games")
        prior = ReturnPrior(artifact)
    fixed = PublicMCTSController(
        args.checkpoint, args.sims, args.leaves, f"/{args.device}:0", root_prior=prior
    )
    fixed.searcher.cfg.total_attack_credit = True
    fixed.searcher.cfg.pc_prior_bonus = args.pc_prior_bonus
    fixed.searcher.cfg.root_halving_candidates = args.root_halving_candidates
    fixed.searcher.cfg.complete_root_t_spins = args.complete_root_t_spins
    result = dict(
        controller="public closed-book PC10 with anytime QTris MCTS fallback",
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=checkpoint_hashes(resolve_checkpoint(args.checkpoint)),
        book_sha256=book_sha,
        overlay_sha256=overlay_sha,
        prefix_overlay_sha256=digest(args.prefix_overlay)
        if args.prefix_overlay
        else None,
        anytime_book=args.anytime_book,
        hint_ms=args.hint_ms,
        fallback_return_prior_sha256=digest(args.fallback_return_prior)
        if args.fallback_return_prior
        else None,
        fallback_finish=args.fallback_finish,
        finish_ms=args.finish_ms,
        opening_table_sha256=opening.sha256 if opening is not None else None,
        prefetch_forced_exit=args.prefetch_forced_exit,
        warm_credit_target=args.warm_credit_target,
        warm_entry_bonus=args.warm_entry_bonus,
        repair_library_sha256=digest(args.repair_library)
        if args.repair_library
        else None,
        salvage_library_sha256=digest(args.salvage_library)
        if args.salvage_library
        else None,
        library_sha256=digest(args.library),
        graph=book.stats(),
        cap=args.steps,
        seeds=seeds,
        device=args.device,
        sims=args.sims,
        leaves=args.leaves,
        worlds=args.full_leaf_worlds or args.worlds,
        anytime=True,
        total_attack_credit=True,
        pc_prior_bonus=args.pc_prior_bonus,
        deadline_ms=DEADLINE_MS,
        enforce_deadline=True,
        decision_ms=args.decision_ms,
        planner_ms=args.planner_ms,
        fallback_ms=args.fallback_ms,
        planner_nodes=args.nodes,
        cache_bits=args.cache_bits,
        episodes=[],
        control_episodes=[],
    )
    if args.visible_survival_library:
        result["visible_survival_library_sha256"] = digest(
            args.visible_survival_library
        )
    if args.protect_high_stack:
        result["protect_high_stack"] = True
    if args.warm_surplus_library:
        result["warm_surplus_library_sha256"] = digest(args.warm_surplus_library)
    if args.couple_public_bags:
        result["coupled_public_bag_sha256"] = digest(
            Path(__file__).with_name("public_bag_coupling.py")
        )
    if args.search_geometry_prior:
        result["search_geometry_prior_sha256"] = digest(args.search_geometry_prior)
    if args.boundary_overlay:
        result["boundary_overlay_sha256"] = digest(args.boundary_overlay)
    law = PressureLaw(args.pressure_chance)
    if args.pressure_chance:
        result["pressure"] = dict(
            chance=law.chance,
            law=law.name,
            reference_id=law.reference_id,
            single_packet_limit=4,
            search_pending_packets=args.search_pending_packets,
            fallback_source_sha256=digest(
                Path(sys.modules[Decision.__module__].__file__)
            ),
        )
    root_logit_scale = 1.0
    if args.visit_calibration:
        calibration = json.loads(args.visit_calibration.read_bytes())
        fitted = set(calibration["train_seeds"]) | set(calibration["validation_seeds"])
        if (
            fitted.intersection(seeds)
            or calibration["checkpoint_sha256"] != result["checkpoint_sha256"]
        ):
            parser.error(
                "Visit calibration requires its parent and separate evaluation seeds"
            )
        root_logit_scale = calibration["inverse_temperatures"]["visit_fit"]
        result["visit_calibration"] = dict(
            sha256=digest(args.visit_calibration), root_logit_scale=root_logit_scale
        )
    if args.guided_finish_library:
        result["guided_finish_library_sha256"] = digest(args.guided_finish_library)
    if args.certified_pc5_book:
        result["certified_pc5_book_sha256"] = digest(args.certified_pc5_book)
    correction = None
    if args.static_pc_leaf:
        if args.hybrid_leaf_value:
            parser.error("Choose one MCTS value correction")
        from static_pc_leaf_value import StaticPCValue

        extra_credits = 0.67
        correction = StaticPCValue(
            args.static_pc_leaf,
            extra_credits * fixed.searcher.cfg.w_attack / fixed.return_scale,
        )
        result["static_pc_leaf"] = dict(
            library_sha256=digest(args.static_pc_leaf), extra_credits=extra_credits
        )
    if args.hybrid_leaf_value:
        from hybrid_leaf_value import LeafCorrection

        artifact = json.loads(args.hybrid_leaf_value.read_bytes())
        fitted_seeds = set(artifact["train_seeds"]) | set(artifact["validation_seeds"])
        if artifact["checkpoint_sha256"] != result[
            "checkpoint_sha256"
        ] or fitted_seeds.intersection(seeds):
            parser.error(
                "Leaf correction requires its parent checkpoint and disjoint evaluation seeds"
            )
        correction = LeafCorrection(artifact)
        result["hybrid_leaf_value_sha256"] = digest(args.hybrid_leaf_value)
    if args.target_repair:
        result["target_repair"] = dict(
            cap_ms=TARGET_REPAIR_MS, reserve_ms=TARGET_REPAIR_RESERVE_MS
        )
    if args.root_halving_candidates:
        result["root_halving_candidates"] = args.root_halving_candidates
    if args.complete_root_t_spins:
        result["complete_root_t_spins"] = True
    if args.full_leaf_worlds:
        result["full_leaf_worlds"] = args.full_leaf_worlds
    arms = (
        [(False, "control_episodes"), (True, "episodes")]
        if args.paired
        else [(True, "episodes")]
    )
    if args.paired_root_t_spins:
        arm_order = ("control_episodes", "episodes")
        runs = [
            (True, key, (seed,), key == "episodes")
            for i, seed in enumerate(seeds)
            for key in (tuple(reversed(arm_order)) if i % 2 else arm_order)
        ]
        result["paired_root_t_spins"] = {
            "order": [[key, one_seed[0]] for _, key, one_seed, _ in runs],
            "treatment": "episodes",
        }
    else:
        runs = [
            (enable, key, seeds, args.complete_root_t_spins) for enable, key in arms
        ]
    for enable_book, key, arm_seeds, complete_spins in runs:
        fixed.searcher.cfg.complete_root_t_spins = complete_spins
        for seed in arm_seeds:
            fallback = anytime_from_fixed(
                fixed,
                args.fallback_ms,
                worlds=args.full_leaf_worlds or args.worlds,
                root_logit_scale=root_logit_scale,
                full_leaf_worlds=bool(args.full_leaf_worlds),
                single_packet_limit=4 if args.pressure_chance else None,
                search_pending_packets=args.search_pending_packets,
            )
            evaluate = fallback.searcher._net_eval
            if correction is not None:
                fallback.searcher._net_eval = correction.wrap(evaluate)
            player = ClosedBookMCTS(
                fallback,
                packed if enable_book else None,
                library,
                args,
                opening if enable_book else None,
                repair_factory(args.repair_library)
                if enable_book and repair_factory
                else None,
                salvage_factory if enable_book else None,
                hint_packed if enable_book else None,
                finish_solver=guided_finish if enable_book else None,
                pc5_book=pc5_book if enable_book else None,
            )
            try:
                with freeze_warm_heap():
                    game = MatchedEnv(seed, law, args.steps)
                    trace = []
                    row = run_episode(
                        player,
                        game,
                        args.steps,
                        True,
                        trace,
                        trace_pressure=bool(args.pressure_chance),
                    )
                row.update(seed=seed, trajectory=trace, book=player.report(trace))
                if args.paired_root_t_spins:
                    row["complete_root_t_spins"] = complete_spins
                result[key].append(row)
                args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                print(
                    key,
                    seed,
                    row["locks"],
                    row["realized_plus_cashable_app"],
                    row["book"]["completed"],
                    row["misses"],
                    flush=True,
                )
            finally:
                player.close()
                fallback.close()
                if correction is not None:
                    fallback.searcher._net_eval = evaluate
    if args.archive:
        from qtris.demo.replay_archive import archive_evaluation

        games = [
            dict(
                seed=row["seed"],
                locks=row["locks"],
                died=row["own_death"],
                counts=dict(attack=row["realized_attack"], breaks=row["breaks"]),
                payable=row["cashable_terminal_surge_potential"],
                trajectory=row["trajectory"],
            )
            for row in result["episodes"]
        ]
        archive_evaluation(
            games,
            title="Closed-book PC10 with anytime QTris MCTS",
            cap=args.steps,
            source=str(args.output),
            pressure=law if law.chance else None,
        )


if __name__ == "__main__":
    main()
