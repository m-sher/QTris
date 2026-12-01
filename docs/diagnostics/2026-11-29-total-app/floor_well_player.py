"""Test an early I triple in a deep floor well through the public guarded player."""

from time import perf_counter

import numpy as np

from qtris.survival.visible_rescue import COLUMNS

REASON = "floor_well_surge"


def choose(position, holes):
    """Select the lowest-cost admitted I triple that opens the lodged floor."""
    obs = position.observation
    board = position.features.board
    active, held = obs.pieces[:2]
    if (
        obs.b2b < 4
        or not held
        or 1 not in (active, held)
        or obs.pending
        or position.pending_packets
        or not position.coverage_complete
        or not position.features.known.all()
        or not board[-12].any()
    ):
        return None
    cap = board[-2]
    if cap.sum() != 9 or not np.all(board[-5:-1] == cap):
        return None
    col = int(np.argmin(cap))
    base = board[-1]
    if not base.any() or base[col] or base.sum() >= 9:
        return None
    height = int(np.argmax(board.any(axis=1)))
    allowance = holes(board) + 2
    offers = []
    for c in position.candidates:
        after = c.after
        if (
            (held if c.is_hold else active) == 1
            and c.breaks
            and not c.possibly_dies
            and c.b2b_bounds == (-1, -1)
            and c.attack_bounds[0] == c.attack_bounds[1]
            and after.known.all()
            and after.scalars[5] == after.scalars[6] >= 3
            and after.board[-1, col]
            and not after.board[:height].any()
            and holes(after.board) <= allowance
        ):
            offers.append(c)
    return min(offers, key=lambda c: (c.board_cost, c.keys), default=None)


class Guard:
    def __init__(self, player, cap):
        self.player = player
        self.original = player.visible_survival
        self.cap = cap
        self.spends = []

    @property
    def events(self):
        return self.original.events

    def decide(self, position, lock, deadline):
        actor = self.player
        if lock + 95 <= self.cap and not self.original.plan:
            candidate = choose(position, actor.fallback._holes.count_holes)
            if candidate is not None and perf_counter() < deadline:
                effect = [
                    -1,
                    int(candidate.after.scalars[1]),
                    int(candidate.after.scalars[5]),
                    int(candidate.attack_bounds[0]),
                    0,
                ]
                self.spends.append(
                    dict(
                        lock=lock,
                        bank=position.observation.b2b,
                        effect=effect,
                        keys=candidate.keys,
                        board=(candidate.after.board @ COLUMNS).tolist(),
                    )
                )
                if actor.attempt is not None:
                    actor._release(REASON)
                return candidate, REASON, None, effect
        return self.original.decide(position, lock, deadline)


class EarlySurge:
    def __init__(self, player, cap):
        self.player, self.cap = player, cap

    def reset(self):
        self.player.reset()
        assert self.player.visible_survival is not None
        self.player.visible_survival = Guard(self.player, self.cap)

    def decide(self, observation):
        return self.player.decide(observation)

    @property
    def last_completed_simulations(self):
        return self.player.last_completed_simulations
