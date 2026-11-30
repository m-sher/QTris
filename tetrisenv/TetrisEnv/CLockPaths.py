import ctypes
from functools import cache
from operator import index
from pathlib import Path

import numpy as np

from .PyTetrisEnv import SPAWN_ROW

_BOARD_SHAPE = (40, 10)
_COL_BITS = np.uint16(1) << np.arange(_BOARD_SHAPE[1], dtype=np.uint16)
_MAX_LOCKS = _BOARD_SHAPE[0] * _BOARD_SHAPE[1] * 4 * 4
_MAX_KEYS = 15

LockPath = tuple[int, int, int, int, tuple[int, ...]]


@cache
def _native_enumerator():
    directory = Path(__file__).resolve().parent
    library = next(directory.glob("pathfinder*.so"), directory / "pathfinder.so")
    try:
        enumerate_paths = ctypes.PyDLL(str(library)).enumerate_lock_paths_c
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            "Rebuild tetrisenv to enable native lock enumeration"
        ) from exc

    enumerate_paths.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_bool,
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.int8, ndim=2, flags="C_CONTIGUOUS"),
    ]
    enumerate_paths.restype = ctypes.c_int
    return enumerate_paths


def _enumerate_locks(
    board: np.ndarray, piece: int, hold: bool, *, direct_only: bool
) -> list[LockPath]:
    board = np.asarray(board)
    if board.shape != _BOARD_SHAPE:
        raise ValueError("Board must have shape (40, 10)")
    piece = index(piece)
    if piece not in range(1, 8):
        raise ValueError("Piece must be a tetromino ID from 1 to 7")

    board_rows = ((board != 0) * _COL_BITS).sum(axis=1, dtype=np.uint16)
    capacity = _BOARD_SHAPE[1] if direct_only else _MAX_LOCKS
    paths = np.empty((capacity, 5 + _MAX_KEYS), dtype=np.int8)
    count = _native_enumerator()(
        board_rows, piece, SPAWN_ROW, 3, hold, direct_only, capacity, paths
    )
    if count < 0:
        raise RuntimeError("Native lock enumeration exceeded its output bound")
    return [
        (rotation, col, row, spin, tuple(keys[:length]))
        for rotation, col, row, spin, length, *keys in paths[:count].tolist()
    ]


def enumerate_locks(board: np.ndarray, piece: int, hold: bool) -> list[LockPath]:
    """Return shortest executable keys for each occupied footprint and spin type."""
    return _enumerate_locks(board, piece, hold, direct_only=False)


def direct_locks(board: np.ndarray, piece: int, hold: bool) -> list[LockPath]:
    """Return locks reachable with up to two side moves before hard drop."""
    return _enumerate_locks(board, piece, hold, direct_only=True)
