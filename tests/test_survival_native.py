from collections import deque
from copy import deepcopy

import numpy as np
import pytest

from TetrisEnv.CB2BSearch import CB2BSearch
from TetrisEnv.CLockPaths import direct_locks, enumerate_locks
from TetrisEnv.Moves import Keys
from TetrisEnv.Pieces import PieceType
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
        auto_push_garbage=False,
    )


def _board(rows):
    board = np.zeros((40, 10), np.uint8)
    board[-len(rows) :] = (np.array(rows)[:, None] >> np.arange(10)) & 1
    return board


def _kick_board():
    return _board([4, 0, 10, 1017, 8, 4, 0, 0])


def _long_path_board():
    return _board(
        [
            130,
            57,
            139,
            16,
            70,
            0,
            40,
            6,
            0,
            0,
            0,
            38,
            104,
            768,
            592,
            16,
            802,
            16,
            140,
            17,
        ]
    )


def _footprint(cells):
    return tuple(sorted(map(tuple, cells.tolist())))


def _descriptor_effects(env, piece, locks):
    orientations = env._rotation_system.orientations[piece]
    return {
        (
            _footprint(orientations[rot] + (row, col - orientations[rot][:, 1].min())),
            spin,
        ): keys
        for rot, col, row, spin, keys in locks
    }


def _playback_effects(env, board, piece, hold):
    start = env._spawn_piece(piece)
    path = (Keys.HOLD,) if hold else ()
    queue = deque([(start, path)])
    visited = set()
    outcomes = {}

    while queue:
        pose, keys = queue.popleft()
        signature = (tuple(pose.loc), pose.r, pose.delta_r, tuple(pose.delta_loc))
        if signature in visited:
            continue
        visited.add(signature)

        landed = env._try_key_vector(
            Keys.key_vectors[Keys.HARD_DROP], deepcopy(pose), board, hard_drop=True
        )
        env._scorer.reset()
        attack, spin = env._scorer.judge(landed, board, board, 1)
        spin_type = (2 if attack == 2 else 1) if piece == PieceType.T else 3
        outcomes.setdefault(
            (_footprint(landed.cells + landed.loc), spin_type if spin else 0),
            keys + (Keys.HARD_DROP,),
        )

        if len(keys) < 14:
            for key in range(Keys.TAP_LEFT, Keys.SOFT_DROP + 1):
                child = env._try_key_vector(
                    Keys.key_vectors[key], deepcopy(pose), board
                )
                queue.append((child, keys + (key,)))
    return outcomes


@pytest.mark.parametrize(
    ("board_fn", "piece", "hold"),
    [
        (_kick_board, PieceType.T, False),
        (_long_path_board, PieceType.I, False),
        (_long_path_board, PieceType.I, True),
    ],
)
def test_lock_paths_match_exhaustive_python_playback(board_fn, piece, hold):
    board = board_fn().astype(np.float32)
    env = _env()
    locks = enumerate_locks(board, piece.value, hold)
    effects = _descriptor_effects(env, piece, locks)
    assert len(locks) == len(effects)
    assert effects == _playback_effects(env, board, piece, hold)


def _execute(env, board, piece, hold_piece, queue, keys):
    env._scorer._b2b = 4
    env._scorer._combo = -1
    return env._execute_action(
        board, board.copy(), env._spawn_piece(piece), hold_piece, queue, keys
    )


def test_long_kick_and_blocked_inputs_score_three_ways_on_one_footprint():
    board = _kick_board()
    env = _env()
    scorer = CB2BSearch()
    impacts = {}

    for rot, col, row, spin, keys in enumerate_locks(board, PieceType.T.value, False):
        if (rot, col, row) != (3, 1, 34):
            continue
        _, clears, attack, is_spin, after, *_ = _execute(
            env, board, PieceType.T, PieceType.N, [PieceType.L, PieceType.J], keys
        )
        native_after, native_clears, native_attack, bank, combo = scorer.lock_score(
            board, PieceType.T.value, rot, col, row, spin, 4, -1
        )
        np.testing.assert_array_equal(after != 0, native_after != 0)
        assert (clears, attack, env._scorer._b2b, env._scorer._combo) == (
            native_clears,
            native_attack,
            bank,
            combo,
        )
        assert is_spin == bool(spin)
        assert clears == 1
        impacts[spin] = (attack, bank, keys[-2])

    assert impacts == {
        0: (5, -1, Keys.ROTATE_180),
        1: (1, 5, Keys.TAP_LEFT),
        2: (3, 5, Keys.ANTICLOCKWISE),
    }


def test_fifteen_key_lock_fits_only_without_hold():
    board = _long_path_board()
    scorer = CB2BSearch()
    env = _env()
    piece = PieceType.I
    unheld = enumerate_locks(board, piece.value, False)
    held = enumerate_locks(board, piece.value, True)
    assert all(len(keys) <= 15 and Keys.HOLD not in keys for *_, keys in unheld)
    assert all(len(keys) <= 15 and keys[0] == Keys.HOLD for *_, keys in held)
    unheld_effects = _descriptor_effects(env, piece, unheld)
    held_effects = _descriptor_effects(env, piece, held)
    assert unheld_effects.keys() - held_effects.keys() == {
        effect for effect, keys in unheld_effects.items() if len(keys) == 15
    }
    assert unheld_effects.keys() > held_effects.keys()

    for rot, col, row, spin, keys in held:
        _, clears, attack, _, after, _, _, new_hold, _ = _execute(
            env, board, PieceType.J, piece, [PieceType.L, PieceType.T], keys
        )
        assert new_hold == PieceType.J
        native_after, native_clears, native_attack, _, _ = scorer.lock_score(
            board, piece.value, rot, col, row, spin, 4, -1
        )
        np.testing.assert_array_equal(after != 0, native_after != 0)
        assert (clears, attack) == (native_clears, native_attack)


def test_direct_locks_keep_above_visible_landings_and_skip_blocked_spawns():
    board = np.zeros((40, 10), np.uint8)
    piece = PieceType.I.value
    board[19, 3:7] = 1
    lock = (0, 3, 17, 0, (Keys.HARD_DROP,))
    assert direct_locks(board, piece, False)[0] == lock
    assert enumerate_locks(board, piece, False)[0] == lock

    board[18, 3] = 1
    assert direct_locks(board, piece, False) == []
    assert enumerate_locks(board, piece, False) == []


def test_legacy_finders_fit_hold_and_hard_drop_in_the_key_budget():
    env = _env()
    finder = env._key_sequence_finder
    board = np.zeros((40, 10), np.uint8)
    piece = env._spawn_piece(PieceType.I)

    sequences = finder.find_all(board, piece, 2, False)
    assert (Keys.START, Keys.HARD_DROP) in map(tuple, sequences)

    # The I is grounded at spawn on this platform, even after a tap left.
    board[19, 3:7] = 1
    for hold, expected_tap in ((False, True), (True, False)):
        expected = (Keys.START, Keys.TAP_LEFT, Keys.HARD_DROP)
        dense, landings = finder.find_placement_candidates(board, piece, 3, hold)
        _, cols, _, _, unique = finder.find_unique_placements(
            board, piece, 3, hold, with_sequences=True
        )

        assert (landings[2 * 4] == 17) == expected_tap
        assert (2 in cols) == expected_tap
        for sequences in (dense[landings >= 0], unique):
            assert len(sequences) > 0
            assert (expected in map(tuple, sequences)) == expected_tap
            for keys in sequences:
                assert keys[keys != Keys.PAD][-1] == Keys.HARD_DROP
                _, clears, _, _, after, *_ = _execute(
                    env,
                    board,
                    PieceType.J if hold else PieceType.I,
                    PieceType.I,
                    [PieceType.L],
                    keys,
                )
                assert clears == 0
                assert np.count_nonzero(after) == 8


def test_short_legacy_beam_roots_replay_the_advertised_descriptors():
    env = _env()
    scorer = CB2BSearch()
    board = np.zeros((40, 10), np.uint8)
    active, held = PieceType.I, PieceType.O
    queue = [PieceType.T, PieceType.L]
    _, _, actions, _, sequences, rows = scorer.search_with_scores(
        board,
        active.value,
        held.value,
        np.array([piece.value for piece in queue], np.int32),
        4,
        -1,
        0,
        search_depth=1,
        beam_width=16,
        max_len=3,
    )

    # The only held lock that fits is O straight down from normalized column four.
    assert actions[actions >= 160].tolist() == [176]
    assert 2 * 4 in actions  # Unheld I still has a slot for the tap left.
    for action, keys, row in zip(actions, sequences, rows, strict=True):
        hold, local_action = divmod(int(action), 160)
        rot, column_and_spin = divmod(local_action, 40)
        col, spin = divmod(column_and_spin, 4)
        piece = held if hold else active
        expected, *_ = scorer.lock_score(
            board, piece.value, rot, col, int(row), spin, 4, -1
        )
        _, _, _, _, played, *_ = _execute(env, board, active, held, queue, keys)
        np.testing.assert_array_equal(played != 0, expected != 0)
