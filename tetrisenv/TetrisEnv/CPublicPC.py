"""Find executable perfect clears within the public preview."""

import ctypes
from dataclasses import dataclass
from functools import cache
from math import isfinite
from operator import index
from pathlib import Path

import numpy as np


_COLS = np.uint16(1) << np.arange(10, dtype=np.uint16)
_MAX_LOCKS = 5
_MAX_COUNTER = np.iinfo(np.int32).max - _MAX_LOCKS
_MAX_NODES = np.iinfo(np.int64).max


@dataclass(frozen=True)
class PublicPCResult:
    """Store the best found path and the search completion status."""

    moves: np.ndarray  # hold, rotation, normalized column, landing row, spin
    keys: np.ndarray  # length-15 key buffers with PAD
    effects: np.ndarray  # bank, combo, clears, attack, died
    nodes: int  # simulated candidate locks
    limited_by: str | None

    @property
    def found(self):
        return len(self.keys) > 0

    @property
    def complete(self):
        return self.limited_by is None


@cache
def _native_pc():
    directory = Path(__file__).resolve().parent
    library = next(directory.glob("b2b_search*.so"), directory / "b2b_search.so")
    try:
        solve = ctypes.CDLL(str(library)).public_pc_solve_c
    except (OSError, AttributeError) as exc:
        raise RuntimeError("Rebuild tetrisenv to enable perfect-clear solving") from exc

    def pointer(dtype, dimensions):
        return np.ctypeslib.ndpointer(
            dtype=dtype, ndim=dimensions, flags="C_CONTIGUOUS"
        )

    solve.argtypes = [
        pointer(np.uint16, 1),
        pointer(np.int32, 1),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        pointer(np.int8, 2),
        pointer(np.int8, 2),
        pointer(np.int32, 2),
    ]
    solve.restype = ctypes.c_int
    return solve


class CPublicPC:
    """Search exact bank-preserving perfect clears on a zero-garbage board."""

    def __init__(self, max_holes=50):
        self.max_holes = -1 if max_holes is None else index(max_holes)
        if max_holes is not None and not 0 <= self.max_holes <= _MAX_COUNTER:
            raise ValueError("Invalid max_holes")
        self._solve = _native_pc()

    def solve(
        self,
        board,
        pieces,
        bank,
        combo,
        *,
        max_locks=5,
        max_nodes=100_000,
        timeout_ms=None,
    ):
        """Return the best attack-plus-surge witness visited within the search budget."""
        board = np.asarray(board)
        if board.shape == (40, 10):
            board = ((board != 0) * _COLS).sum(axis=-1, dtype=np.uint16)
        elif (
            board.shape != (40,)
            or not np.issubdtype(board.dtype, np.integer)
            or np.any((board < 0) | (board > 1023))
        ):
            raise ValueError("Expected a [40,10] occupancy board or [40] row masks")
        board = np.ascontiguousarray(board, dtype=np.uint16)
        pieces = np.asarray(pieces)
        if (
            pieces.shape != (7,)
            or not np.issubdtype(pieces.dtype, np.integer)
            or np.any(pieces < (1, 0, 1, 1, 1, 1, 1))
            or np.any(pieces > 7)
        ):
            raise ValueError("Expected active, hold, and five previews")
        pieces = np.ascontiguousarray(pieces, dtype=np.int32)
        bank = index(bank)
        combo = index(combo)
        if not -1 <= bank <= _MAX_COUNTER or not -1 <= combo <= _MAX_COUNTER:
            raise ValueError("Invalid B2B or combo counter")
        max_locks = index(max_locks)
        max_nodes = _MAX_NODES if max_nodes is None else index(max_nodes)
        if not 1 <= max_locks <= _MAX_LOCKS or not 0 <= max_nodes <= _MAX_NODES:
            raise ValueError("Expected 1–5 locks and a nonnegative node budget")
        seconds = -1.0 if timeout_ms is None else float(timeout_ms) / 1000
        if timeout_ms is not None and (not isfinite(seconds) or seconds < 0):
            raise ValueError("Expected a finite, nonnegative time budget")

        nodes = ctypes.c_int64()
        limit = ctypes.c_int()
        moves = np.empty((_MAX_LOCKS, 5), dtype=np.int8)
        keys = np.empty((_MAX_LOCKS, 15), dtype=np.int8)
        effects = np.empty((_MAX_LOCKS, 5), dtype=np.int32)
        length = self._solve(
            board,
            pieces,
            bank,
            combo,
            max_locks,
            self.max_holes,
            max_nodes,
            seconds,
            ctypes.byref(nodes),
            ctypes.byref(limit),
            moves,
            keys,
            effects,
        )
        if length < 0:
            raise RuntimeError(
                "Native perfect-clear solver exceeded its storage bounds"
            )
        limited_by = (None, "nodes", "time")[limit.value]
        return PublicPCResult(
            moves[:length], keys[:length], effects[:length], nodes.value, limited_by
        )
