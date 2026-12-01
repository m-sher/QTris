"""Return to an empty board through a short public certificate during MCTS fallback."""

from collections import deque
from time import perf_counter

from column_pc_repair import RepairPlan
from retro_book import Action


_POLISH_SECONDS = 0.004
_POLISH_MATCH_RESERVE = 0.001


def _finish_route(steps, before, queue, hand, bank, combo):
    for index, step in enumerate(steps):
        after = tuple(step.board)
        after = after[next((i for i, row in enumerate(after) if row), len(after)) :]
        action = Action((), after, step.keys, step.hold, 1, step.lines, 0)
        effect = (step.bank, step.combo, step.lines, step.attack, 0)
        yield before, hand, bank, combo, queue[index:], action, effect
        before, hand, bank, combo = after, step.hold, step.bank, step.combo


class FallbackFinish:
    def __init__(self, solver, *, polish=False):
        self.solver = solver
        self.polish = polish
        self.route = deque()
        self.events = []

    def _polish(self, position, lock, queue, deadline, match):
        started = perf_counter()
        search_deadline = min(
            started + _POLISH_SECONDS, deadline - _POLISH_MATCH_RESERVE
        )
        if search_deadline <= started:
            return None

        if any(not entry[-2].board for entry in tuple(self.route)[:-1]):
            return None
        board, hand, bank, combo, *_ = self.route[0]
        _, _, _, _, _, last_action, last_effect = self.route[-1]
        generated = sum(entry[-1][3] for entry in self.route)
        last_bank, last_combo = last_effect[:2]
        credit = generated + last_bank - bank
        try:
            result = self.solver.solve(
                (0,) * (40 - len(board)) + board,
                queue,
                hand,
                bank,
                combo,
                locks=len(self.route),
                deadline=search_deadline,
                min_credit=credit + 1,
            )
        except (ValueError, RuntimeError):
            return None
        plan = result.plan
        if (
            result.status not in {"certified", "optimal"}
            or not isinstance(plan, RepairPlan)
            or len(plan.steps) != len(self.route)
            or plan.generated < generated
            or plan.credit <= credit
        ):
            return None

        last = plan.steps[-1]
        if (
            any(last.board)
            or last.hold != last_action.held
            or last.bank < last_bank
            or last.combo < last_combo
            or plan.generated != sum(step.attack for step in plan.steps)
            or plan.credit != plan.generated + last.bank - bank
            or any(not any(step.board) for step in plan.steps[:-1])
            or any(
                before.bank > after.bank
                for before, after in zip(plan.steps, plan.steps[1:])
            )
        ):
            return None
        route = deque(_finish_route(plan.steps, board, queue, hand, bank, combo))
        action, effect = route[0][-2:]
        admitted = match(position, action, effect)
        if (
            admitted is None
            or admitted[0].keys != action.keys
            or perf_counter() >= deadline
        ):
            return None

        generated_gain = plan.generated - generated
        bank_gain = last.bank - last_bank
        event = self.events[-1]
        event["credit"] += generated_gain + bank_gain
        event.setdefault("polishes", []).append(
            dict(lock=lock, generated_gain=generated_gain, bank_gain=bank_gain)
        )
        self.route = route
        return admitted, action

    def choose(self, position, lock, remaining, deadline, match, board_word):
        obs = position.observation
        active, hold, *preview = obs.pieces
        if (
            obs.pending
            or obs.b2b < 4
            or not hold
            or not position.coverage_complete
            or not position.features.known.all()
            or position.timed_out
        ):
            self.route.clear()
            return None
        board = board_word(position.features.board)
        if not board:
            self.route.clear()
            return None
        queue = (active, *preview)
        if not self.route:
            cells = sum(row.bit_count() for row in board)
            height = sum(bool(row) for row in board)
            for n in range(1, min(6, remaining) + 1):
                rows, residue = divmod(cells + 4 * n, 10)
                if residue or rows < height or perf_counter() >= deadline:
                    continue
                plan = self.solver.solve(
                    (0,) * (40 - len(board)) + board,
                    queue,
                    hold,
                    obs.b2b,
                    obs.combo,
                    locks=n,
                    deadline=deadline,
                    min_credit=2 * rows,
                ).plan
                if plan is None:
                    continue
                self.route.extend(
                    _finish_route(plan.steps, board, queue, hold, obs.b2b, obs.combo)
                )
                self.events.append(
                    dict(
                        start=lock,
                        length=n,
                        credit=plan.credit,
                        played=0,
                        completed=False,
                    )
                )
                break
        if not self.route:
            return None
        before, hand, bank, combo, known, action, effects = self.route[0]
        if (before, hand, bank, combo) != (board, hold, obs.b2b, obs.combo) or queue[
            : len(known)
        ] != known:
            self.route.clear()
            return None
        result = match(position, action, effects)
        if result is None or perf_counter() >= deadline:
            self.route.clear()
            return None
        if self.polish and len(self.route) > 1:
            improved = self._polish(position, lock, queue, deadline, match)
            if improved is not None:
                result, action = improved
        candidate, effect = result
        self.route.popleft()
        self.events[-1]["played"] += 1
        self.events[-1]["completed"] = not self.route
        return candidate, "public_pc_finish", action, effect
