"""Plan repeated J and L orbits from the public board and five previews."""

import ctypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import TetrisEnv
from TetrisEnv import Keys, PieceType

from qtris.survival.controller import PublicObservation
from qtris.survival.game import serialize

_BITS = np.uint16(1) << np.arange(10, dtype=np.uint16)
_RECOVERY_HEIGHT = 15
WASH_MAX_KEYS = 19  # Hold, two translations, three entry keys, two laps and hard drop


@cache
def _native_search():
    directory = Path(TetrisEnv.__file__).parent
    try:
        library = next(directory.glob("b2b_search*.so"))
        search = ctypes.CDLL(str(library)).washing_bottom_search_c
    except (StopIteration, OSError, AttributeError) as exc:
        raise RuntimeError("Rebuild tetrisenv to enable Washing Machine") from exc

    def vector(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags="C_CONTIGUOUS")

    search.argtypes = [
        vector(np.uint16),
        vector(np.int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_double,
        ctypes.c_int,
        vector(np.int8),
        vector(np.int32),
    ]
    search.restype = ctypes.c_int
    return search


@dataclass(frozen=True)
class WashDecision:
    keys: tuple[int, ...]
    first_wash: int
    depth: int
    recovering: bool

    @property
    def reason(self):
        if self.recovering:
            return "Downstacking"
        if self.first_wash == 1:
            return "Washing Machine"
        if self.first_wash:
            return f"Orbit in {self.first_wash} locks"
        return f"Beam depth {self.depth}"


class WashingMachine:
    """Plan legal orbits until the visible stack and pending garbage need relief."""

    def __init__(self, *, width=96, depth=6, pursue=True, budget_ms=70):
        if not 1 <= width <= 512 or not 1 <= depth <= 6:
            raise ValueError("Expected width 1 to 512 and depth 1 to 6")
        if not np.isfinite(budget_ms) or budget_ms < 0:
            raise ValueError("Expected a finite, nonnegative planning budget")
        self.search = _native_search()
        self.width = width
        self.depth = depth
        self.pursue = pursue
        self.seconds = budget_ms / 1000

    def triangle_keys(self, observation):
        """Limit the adapter's buffered queue to the five visible previews."""
        public = dict(observation, pieces=observation["pieces"][:7])
        return serialize(self.decide(public).keys, WASH_MAX_KEYS)

    def decide(self, observation):
        state = PublicObservation.read(observation)
        board = np.zeros(40, dtype=np.uint16)
        board[-24:] = (state.board * _BITS).sum(axis=1, dtype=np.uint16)
        occupied = np.flatnonzero(board)
        height = len(board) - int(occupied[0]) if occupied.size else 0
        pursue = (
            self.pursue
            and state.pending < 6
            and height + state.pending < _RECOVERY_HEIGHT
        )
        keys = np.empty(WASH_MAX_KEYS, dtype=np.int8)
        info = np.zeros(2, dtype=np.int32)
        length = self.search(
            board,
            np.array(state.pieces, dtype=np.int32),
            state.b2b,
            state.combo,
            state.pending,
            self.width,
            self.depth,
            pursue,
            self.seconds,
            len(keys),
            keys,
            info,
        )
        if length < 0:
            raise RuntimeError("Washing Machine search failed")
        action = tuple(keys[:length].tolist()) if length else (Keys.HARD_DROP,)
        return WashDecision(
            action, *info.tolist(), recovering=self.pursue and not pursue
        )


def orbit_frames(env, keys):
    """Replay a lock and verify nine successive poses around one occupied cell."""
    piece = env._spawn_piece(env._active_piece.piece_type)
    frames = []
    entered = False
    if keys[-1] != Keys.HARD_DROP or keys.count(Keys.HARD_DROP) != 1:
        raise ValueError("Expected one final hard drop")
    for i, key in enumerate(keys):
        if key == Keys.HOLD and not i:
            _, piece, _, _ = env._try_hold(
                True, piece, env._hold_piece, env._queue.copy()
            )
            continue
        if entered and key in (Keys.CLOCKWISE, Keys.ANTICLOCKWISE, Keys.HARD_DROP):
            frames.append(piece.cells + piece.loc)
        piece = env._try_key_vector(
            Keys.key_vectors[key], piece, env._board, hard_drop=key == Keys.HARD_DROP
        )
        if key in (Keys.CLOCKWISE, Keys.ANTICLOCKWISE) and piece.r == 0:
            entered = True

    if len(frames) != 9 or piece.piece_type not in (PieceType.J, PieceType.L):
        raise ValueError("Expected two J or L revolutions")
    cells = np.stack(frames)
    center = cells.min(axis=(0, 1)) + 1
    y, x = center
    if (
        not env._board[y, x]
        or np.count_nonzero(env._board[y - 1 : y + 2, x - 1 : x + 2]) != 1
    ):
        raise ValueError("Missing isolated center")
    expected = {tuple(cell) for cell in frames[0] - center}
    turn = 1 if piece.piece_type == PieceType.L else -1
    if expected != {(1, -1), (1, 0), (1, 1), (0, turn)} or not np.array_equal(
        frames[-1], piece.cells + piece.loc
    ):
        raise ValueError("Expected a resting lock below the center")
    for frame in frames[1:]:
        expected = {(turn * col, -turn * row) for row, col in expected}
        if {tuple(cell) for cell in frame - center} != expected:
            raise ValueError("Piece left the orbit")
    return piece.piece_type.value, cells
