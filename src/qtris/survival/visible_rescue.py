"""Certify a forced B2B release over the six visible zero-garbage locks."""

from collections import deque
import ctypes
from time import perf_counter

import numpy as np

COLUMNS = 1 << np.arange(10, dtype=np.uint16)


class VisibleSurvival:
    def __init__(self, library, max_holes, *, cap=None):
        self.query = ctypes.CDLL(str(library.resolve())).visible_survival_c

        def array(dtype, ndim):
            return np.ctypeslib.ndpointer(dtype=dtype, ndim=ndim, flags="C_CONTIGUOUS")

        self.query.argtypes = [
            array(np.uint16, 1),
            array(np.int32, 1),
            *([ctypes.c_int] * 4),
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            array(np.uint16, 2),
            array(np.int32, 2),
            array(np.int8, 2),
            array(np.int8, 1),
        ]
        self.query.restype = ctypes.c_int
        self.max_holes = max_holes
        self.cap = cap
        self.plan = deque()
        self.events = []

    def decide(self, position, lock, deadline):
        obs = position.observation
        if (
            obs.pending
            or not obs.pieces[1]
            or not position.coverage_complete
            or not position.features.known.all()
        ):
            self.plan.clear()
            return None
        if not self.plan and (
            obs.b2b < 4
            or not position.features.board[:22].any()
            or (self.cap is not None and lock + 5 > self.cap)
        ):
            return None
        board = np.asarray(position.features.board @ COLUMNS, dtype=np.uint16)
        if not self.plan:
            raw = np.array((obs.pieces[0], *obs.pieces[2:]), dtype=np.int32)
            boards = np.empty((6, 40), np.uint16)
            effects = np.empty((6, 5), np.int32)
            keys = np.empty((6, 15), np.int8)
            holds = np.empty(6, np.int8)
            nodes = ctypes.c_int64()
            began = perf_counter()
            seconds = min(0.022, deadline - began - 0.003)
            if seconds <= 0:
                return None
            status = self.query(
                board,
                raw,
                obs.pieces[1],
                obs.b2b,
                obs.combo,
                board.size * len(COLUMNS) if self.max_holes is None else self.max_holes,
                seconds,
                200000,
                ctypes.byref(nodes),
                boards,
                effects,
                keys,
                holds,
            )
            self.events.append(
                dict(
                    lock=lock,
                    status=status,
                    nodes=nodes.value,
                    ms=1000 * (perf_counter() - began),
                )
            )
            if status != 2:
                return None
            before, hand, bank, combo = board, obs.pieces[1], obs.b2b, obs.combo
            for i in range(6):
                self.plan.append(
                    (
                        before,
                        raw[i],
                        hand,
                        bank,
                        combo,
                        boards[i],
                        int(holds[i]),
                        effects[i].tolist(),
                        tuple(map(int, keys[i][keys[i] != 11])),
                    )
                )
                before, hand, bank, combo = boards[i], holds[i], *effects[i, :2]
        before, card, hand, bank, combo, after, new_hand, effect, keys = self.plan[0]
        if (card, hand, bank, combo) != (
            obs.pieces[0],
            obs.pieces[1],
            obs.b2b,
            obs.combo,
        ) or not np.array_equal(before, board):
            self.plan.clear()
            return None
        post_bank, post_combo, rows, attack, _ = effect
        for candidate in position.candidates:
            state = candidate.after
            if (
                candidate.is_hold == (keys[0] == 1)
                and not candidate.possibly_dies
                and candidate.b2b_bounds == (post_bank, post_bank)
                and candidate.attack_bounds == (attack, attack)
                and state.known.all()
                and state.pieces[1] == new_hand
                and tuple(state.scalars[:3]) == (post_bank, post_combo, 0)
                and tuple(state.scalars[5:7]) == (rows, rows)
                and np.array_equal(state.board @ COLUMNS, after)
            ):
                if perf_counter() >= deadline:
                    self.plan.clear()
                    return None
                self.plan.popleft()
                return candidate, "visible_survival_rescue", None, effect
        self.plan.clear()
        return None
