from itertools import product
from math import floor, log1p

import numpy as np
import pytest

from TetrisEnv.CB2BSearch import CB2BSearch
from TetrisEnv.CLockPaths import enumerate_locks
from TetrisEnv.Moves import Keys
from TetrisEnv.Pieces import PieceType
from TetrisEnv.PyTetris1v1Env import PyTetris1v1Env
from TetrisEnv.PyTetrisEnv import PyTetrisEnv


def _env():
    return PyTetrisEnv(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=0,
        idx=0,
        garbage_chance=0.0,
    )


def _pick_landing(board, piece, rotation, column, spin, row=None):
    return next(
        candidate
        for candidate in enumerate_locks(board, piece.value, False)
        if (candidate[0], candidate[1], candidate[3]) == (rotation, column, spin)
        and (row is None or candidate[2] == row)
    )


def _oracle(clears, difficult, base, bank, combo):
    if not clears:
        return 0, bank, -1
    subtotal = base + int(bank >= 0)
    bonus = max(0, combo)
    multiplied = (
        subtotal * (4 + bonus) // 4 if subtotal else floor(log1p(5 * bonus / 4))
    )
    paid = bank if not difficult and bank >= 4 else 0
    return multiplied + paid, bank + 1 if difficult else -1, combo + 1


@pytest.mark.parametrize(
    ("clears", "spin", "pc", "base"),
    [
        (0, 0, False, 0),
        (1, 0, False, 0),
        (2, 0, False, 1),
        (3, 0, False, 2),
        (4, 0, False, 4),
        (4, 0, True, 5),
        (1, 1, False, 0),
        (1, 2, False, 2),
        (1, 3, False, 0),
    ],
)
def test_exact_key_and_c_scorers_match_integer_attack_oracle(clears, spin, pc, base):
    env, native = _env(), CB2BSearch()
    board = np.zeros((40, 10), dtype=np.float32)
    if spin == 3:
        masks = np.array([995, 999, 995])
        board[-3:] = (masks[:, None] >> np.arange(10)) & 1
        piece = PieceType.S
        lock = _pick_landing(board, piece, 0, 2, spin, 38)
    elif spin:
        masks = np.array([4, 0, 10, 1017, 8, 4, 0, 0])
        board[-8:] = (masks[:, None] >> np.arange(10)) & 1
        piece = PieceType.T
        lock = _pick_landing(board, piece, 3, 1, spin, 34)
    else:
        if clears:
            board[-clears:, :] = 1
            board[-clears:, 5] = 0
            if clears == 4 and not pc:
                board[-5, 9] = 1
        piece = PieceType.I
        lock = _pick_landing(board, piece, 1, 5, 0)
    rot, col, row, _, keys = lock
    difficult = bool(spin or clears == 4 or pc)
    for bank, combo in product((-1, 0, 3, 4, 38), (-1, 0, 1, 2, 3, 6, 13, 50)):
        expected = _oracle(clears, difficult, base, bank, combo)
        env._scorer._b2b, env._scorer._combo = bank, combo
        env._active_piece = env._spawn_piece(piece)
        _, lines, attack, is_spin, after, *_ = env._execute_action(
            board, board, env._active_piece, PieceType.N, [PieceType.L], keys
        )
        scored, native_lines, native_attack, next_bank, next_combo = native.lock_score(
            board, piece.value, rot, col, row, spin, bank, combo
        )
        assert lines == native_lines == clears
        if clears:
            assert bool(after.any()) != pc
        assert bool(is_spin) == bool(spin)
        assert (attack, env._scorer._b2b, env._scorer._combo) == expected
        assert (native_attack, next_bank, next_combo) == expected
        np.testing.assert_array_equal(after, scored)


def test_action_executes_only_the_first_hard_drop():
    env = _env()
    env.reset()
    env._active_piece = env._spawn_piece(PieceType.I)
    env._board[-1, [0, 1, 2, 7, 8, 9]] = 1
    env._vis_board[:] = env._board
    initial_queue = env._queue.copy()
    keys = np.full(15, Keys.PAD, dtype=np.int64)
    keys[:4] = Keys.START, Keys.HARD_DROP, Keys.HOLD, Keys.HARD_DROP
    result = env.step(keys)
    assert result.reward["clear"] == 1
    assert result.reward["attack"] == 5
    assert env._scorer._b2b == env._scorer._combo == 0
    assert env._active_piece.piece_type == initial_queue[0]
    assert env._hold_piece == PieceType.N
    assert env._queue[:4] == initial_queue[1:]
    assert not env._board.any()


def test_missing_hard_drop_leaves_solo_and_duel_unplayed():
    solo = _env()
    duel = PyTetris1v1Env(5, 50, None, 15, False, 0, 0)
    solo.reset()
    duel.reset()
    valid = np.full(15, Keys.PAD, dtype=np.int64)
    valid[:2] = Keys.START, Keys.HARD_DROP
    incomplete = valid.copy()
    incomplete[1] = Keys.HOLD

    with pytest.raises(ValueError, match="hard drop"):
        solo.step(incomplete)
    with pytest.raises(ValueError, match="hard drop"):
        duel.step(np.concatenate((valid, incomplete)))

    assert solo._step_num == duel._step_num == 0
    for side in (solo, duel._env1, duel._env2):
        assert side._hold_piece == PieceType.N
        assert side._scorer._b2b == side._scorer._combo == -1
        assert not side._board.any()
