"""Add an isolated seven-lock certificate to a live ten-lock book attempt."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import payable
from column_pc_repair import UniversalRepairPlan
from retro_book import Action

MAX_REPAIR_MS = 40
MATCH_RESERVE = 0.002
BASELINE_RESERVE = 0.004


@dataclass
class Commitment:
    lock: int
    supply: tuple
    proof: UniversalRepairPlan
    record: dict


def h7_factory(original, solver):
    from public_mcts_closed_book import board_word, exact_action

    class WarmH7(original.func):
        def reset(self):
            super().reset()
            self.h7 = None
            self.h7_queries = []
            self.h7_goal = (len(self.packed.book.nodes) - 1,)
            assert self.packed.book.done(self.h7_goal)

        def snapshot(self, position, lock):
            attempt = self.attempt
            if attempt is None:
                return False
            obs = position.observation
            return (
                len(attempt.proposals) == 3
                and lock == attempt.start_lock + 3
                and attempt.mature
                and attempt.repair_start is None
                and attempt.salvage_start is None
                and (self.args.steps is None or self.args.steps - lock + 1 >= 7)
                and not obs.pending
                and obs.pieces[1] != 0
                and position.coverage_complete
                and position.features.known.all()
                and not position.timed_out
                and len(position.bag_remainders) == 1
                and obs.combo <= 100
                and self.expected(position)
                and self.packed.book.nodes[attempt.states[0]] == (3, attempt.board)
            )

        def expected(self, position):
            attempt = self.attempt
            active, hold, *previews = position.observation.pieces
            visible = (active, *previews)
            return (
                board_word(position.features.board) == attempt.board
                and (hold, position.observation.b2b, position.observation.combo)
                == (attempt.hold, attempt.bank, attempt.combo)
                and visible[: len(attempt.raw_prefix)] == attempt.raw_prefix
            )

        def advance_h7(self, position, choice, proof, offset, lock, deadline):
            obs = position.observation
            attempt = self.attempt
            active, held, *preview = obs.pieces
            visible = (active, *preview)
            if offset < 6:
                step = proof.prefix[offset]
            else:
                step = proof.final.resolve(active, held)
            end = offset == 6
            states = self.h7_goal if end else attempt.states
            action = Action(
                states,
                board_word_ints(step.board),
                step.keys,
                step.hold,
                1,
                step.lines,
                0,
            )
            effects = (step.bank, step.combo, step.lines, step.attack, 0)
            match = exact_action(position, action, effects)
            if match is None or perf_counter() >= deadline:
                return None
            result = self._advance(
                attempt,
                action,
                match,
                visible,
                lock,
                complete=end,
                reason="pc_book_warm",
            )
            choice.record["played"] = offset + 1
            if end:
                choice.record.update(
                    status="completed",
                    final_active=active,
                    final_hold=held,
                    final_keys=result[0].keys,
                )
                self.h7 = None
            else:
                self.h7 = choice
            return result

        def follow_h7(self, position, lock, deadline):
            choice = self.h7
            obs = position.observation
            active, held, *preview = obs.pieces
            offset = lock - choice.lock
            if (
                not 1 <= offset <= 6
                or self.attempt is None
                or len(self.attempt.proposals) != 3 + offset
                or obs.pending
                or not position.coverage_complete
                or not position.features.known.all()
                or position.timed_out
                or not self.expected(position)
                or (active, *preview)[: 6 - offset] != choice.supply[offset:]
                or (offset == 6 and held != choice.proof.final.held)
            ):
                reason = "wild_h7_observation_changed"
            else:
                result = self.advance_h7(
                    position, choice, choice.proof, offset, lock, deadline
                )
                if result is not None:
                    return result
                reason = (
                    "wild_h7_deadline"
                    if perf_counter() >= deadline
                    else "wild_h7_no_exact_key"
                )
            self.h7 = None
            choice.record["status"] = reason
            self._release(reason)
            return None

        def try_h7(self, position, visible, lock, deadline, need, forecast):
            now = perf_counter()
            action_deadline = min(
                now + MAX_REPAIR_MS / 1000, deadline - BASELINE_RESERVE
            )
            native_deadline = action_deadline - MATCH_RESERVE
            if now >= native_deadline:
                return None
            obs = position.observation
            record = dict(
                lock=lock,
                target=need,
                graph_win=forecast.get("target_suffixes"),
                graph_total=forecast.get("total_future_suffixes"),
                played=0,
            )
            self.h7_queries.append(record)
            try:
                result = solver.solve_wild_final(
                    position.features.board,
                    visible,
                    obs.pieces[1],
                    obs.b2b,
                    obs.combo,
                    deadline=native_deadline,
                    min_credit=max(0, need),
                    max_nodes=1_000_000,
                )
            except (RuntimeError, ValueError):
                record.update(
                    status="invalid_certificate", ms=(perf_counter() - now) * 1000
                )
                return None
            plan = result.plan
            record.update(
                status=result.status, native_ms=result.milliseconds, nodes=result.nodes
            )
            if isinstance(plan, UniversalRepairPlan) and len(plan.prefix) == 6:
                record.update(
                    credit=plan.credit,
                    generated=plan.generated,
                    bank_delta=plan.payable_delta,
                    prefix_keys=[s.keys for s in plan.prefix],
                    final_reserve=plan.final.held,
                    final_hold_keys=plan.final.keys_with_hold,
                )
                choice = Commitment(lock, visible, plan, record)
                choice_result = self.advance_h7(
                    position, choice, plan, 0, lock, action_deadline
                )
                if choice_result is not None:
                    record.update(status="active", ms=(perf_counter() - now) * 1000)
                    return choice_result
                record["status"] = (
                    "wild_h7_first_deadline"
                    if perf_counter() >= action_deadline
                    else "wild_h7_first_no_exact_key"
                )
            record["ms"] = (perf_counter() - now) * 1000
            return None

        def _plan(self, position, lock, deadline):
            if self.h7 is not None:
                return self.follow_h7(position, lock, deadline)
            if not self.snapshot(position, lock):
                return super()._plan(position, lock, deadline)
            attempt = self.attempt
            obs = position.observation
            active, held, *preview = obs.pieces
            visible = (active, *preview)
            need = (
                attempt.target
                - attempt.attack
                - payable(obs.b2b)
                + payable(attempt.start_bank)
            )
            saved, forecast = self._book_query(
                attempt.states,
                visible,
                position.bag_remainders[0],
                held,
                obs.b2b,
                obs.combo,
                need,
                entry=False,
                deadline=deadline,
            )
            if forecast.get("total_future_suffixes", 0) > forecast.get(
                "target_suffixes", 0
            ):
                choice = self.try_h7(position, visible, lock, deadline, need, forecast)
                if choice is not None:
                    self.queries.append(
                        dict(
                            lock=lock,
                            entering=False,
                            mature=True,
                            target=attempt.target,
                            **forecast,
                        )
                    )
                    return choice
            with patch.object(self, "_book_query", return_value=(saved, forecast)):
                return super()._plan(position, lock, deadline)

        def report(self, trace):
            result = super().report(trace)
            if self.h7 is not None:
                self.h7.record["status"] = "episode_end"
            result["wild_h7_queries"] = self.h7_queries
            return result

    return partial(WarmH7, **original.keywords)


def board_word_ints(rows):
    return tuple(rows[next((i for i, r in enumerate(rows) if r), len(rows)) :])
