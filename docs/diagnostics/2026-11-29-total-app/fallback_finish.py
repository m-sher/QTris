"""Return to an empty board through a short public certificate during MCTS fallback."""

from collections import deque
from time import perf_counter

from retro_book import Action


class FallbackFinish:
    def __init__(self, solver):
        self.solver = solver
        self.route = deque()
        self.events = []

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
                before, hand, bank, combo = board, hold, obs.b2b, obs.combo
                for k, s in enumerate(plan.steps):
                    after = tuple(s.board)
                    after = after[
                        next((j for j, x in enumerate(after) if x), len(after)) :
                    ]
                    action = Action((), after, s.keys, s.hold, 1, s.lines, 0)
                    effects = (s.bank, s.combo, s.lines, s.attack, 0)
                    self.route.append(
                        (before, hand, bank, combo, queue[k:], action, effects)
                    )
                    before, hand, bank, combo = after, s.hold, s.bank, s.combo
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
        candidate, effect = result
        self.route.popleft()
        self.events[-1]["played"] += 1
        self.events[-1]["completed"] = not self.route
        return candidate, "public_pc_finish", action, effect
