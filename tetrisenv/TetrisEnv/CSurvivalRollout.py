"""Enumerate and score independent zero-garbage states in a native batch."""

import ctypes
from dataclasses import dataclass
from functools import cache
from operator import index
from pathlib import Path

import numpy as np


_COLS = np.uint16(1) << np.arange(10, dtype=np.uint16)
_MAX_COUNTER = np.iinfo(np.int32).max - 1


@dataclass(frozen=True)
class RolloutBatch:
    """Store action ranges, descriptors, PAD-filled keys, and exact afterstates."""

    offsets: np.ndarray
    moves: np.ndarray  # hold, rotation, normalized column, landing row, spin
    keys: np.ndarray
    boards: np.ndarray  # uint16 row masks
    effects: np.ndarray  # bank, combo, clears, attack, died
    next_pieces: np.ndarray  # active, hold, previews with -1 for unrevealed slots
    board_cost: np.ndarray


@cache
def _native_rollout():
    directory = Path(__file__).resolve().parent
    library = next(directory.glob("b2b_search*.so"), directory / "b2b_search.so")
    try:
        rollout = ctypes.CDLL(str(library)).survival_rollout_c
    except (OSError, AttributeError) as exc:
        raise RuntimeError("Rebuild tetrisenv to enable survival rollouts") from exc

    def pointer(dtype, dimensions):
        return np.ctypeslib.ndpointer(
            dtype=dtype, ndim=dimensions, flags="C_CONTIGUOUS"
        )

    rollout.argtypes = [
        pointer(np.uint16, 2),
        pointer(np.int32, 2),
        pointer(np.int32, 1),
        pointer(np.int32, 1),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        pointer(np.int64, 1),
        pointer(np.int8, 2),
        pointer(np.int8, 2),
        pointer(np.uint16, 2),
        pointer(np.int32, 2),
        pointer(np.int8, 2),
        pointer(np.float32, 1),
    ]
    rollout.restype = ctypes.c_int64
    return rollout


def _counter(values, batch, name):
    values = np.asarray(values)
    if (
        values.shape != (batch,)
        or not np.issubdtype(values.dtype, np.integer)
        or np.any((values < -1) | (values > _MAX_COUNTER))
    ):
        raise ValueError(f"Expected {batch} valid {name} counters")
    return np.ascontiguousarray(values, dtype=np.int32)


class CSurvivalRollout:
    """Simulate exact lock outcomes for batches of fully known public states."""

    def __init__(self, max_holes=50):
        self.max_holes = -1 if max_holes is None else index(max_holes)
        if max_holes is not None and not 0 <= self.max_holes <= _MAX_COUNTER:
            raise ValueError("Invalid max_holes")
        self._rollout = _native_rollout()

    def enumerate(self, boards, pieces, b2b, combo):
        """Return all playable locks in shortest-key, then lexicographic order."""
        boards = np.asarray(boards)
        if boards.ndim == 3 and boards.shape[1:] == (40, 10):
            rows = ((boards != 0) * _COLS).sum(axis=-1, dtype=np.uint16)
        elif (
            boards.ndim == 2
            and boards.shape[1] == 40
            and np.issubdtype(boards.dtype, np.integer)
            and not np.any((boards < 0) | (boards > 1023))
        ):
            rows = boards
        else:
            raise ValueError("Expected [B,40,10] occupancy or [B,40] row masks")
        rows = np.ascontiguousarray(rows, dtype=np.uint16)
        batch = len(rows)
        pieces = np.asarray(pieces)
        if (
            pieces.shape != (batch, 7)
            or not np.issubdtype(pieces.dtype, np.integer)
            or np.any(pieces < (1, 0, 1, 1, 1, 1, 1))
            or np.any(pieces > 7)
        ):
            raise ValueError("Expected active, hold, and five previews for each board")
        pieces = np.ascontiguousarray(pieces, dtype=np.int32)
        banks = _counter(b2b, batch, "B2B")
        combos = _counter(combo, batch, "combo")

        offsets = np.empty(batch + 1, dtype=np.int64)
        capacity = batch * 96
        while True:
            outputs = (
                np.empty((capacity, 5), dtype=np.int8),
                np.empty((capacity, 15), dtype=np.int8),
                np.empty((capacity, 40), dtype=np.uint16),
                np.empty((capacity, 5), dtype=np.int32),
                np.empty((capacity, 7), dtype=np.int8),
                np.empty(capacity, dtype=np.float32),
            )
            count = self._rollout(
                rows,
                pieces,
                banks,
                combos,
                batch,
                self.max_holes,
                capacity,
                offsets,
                *outputs,
            )
            if count < 0:
                raise RuntimeError("Native rollout exceeded its output bounds")
            if count <= capacity:
                return RolloutBatch(offsets, *(array[:count] for array in outputs))
            capacity = count
