import numpy as np
import pytest
from TetrisEnv.CSurvivalRollout import CSurvivalRollout
from TetrisEnv.Moves import Keys
from TetrisEnv.Pieces import PieceType
from TetrisEnv.TetrioRandom import TetrioRNG

from qtris.survival.game import MatchedEnv, PressureLaw


def _piece_ids(sequence):
    return [PieceType[piece].value if piece != "?" else -1 for piece in sequence]


def _assert_lock(game, keys, known, revealed, bottom, played=None):
    before = game.public()
    bank, combo, _ = before["b2b_combo_garbage"]
    board = np.pad(before["board"][..., 0], ((16, 0), (0, 0)))
    rollout = CSurvivalRollout().enumerate(
        [board], [before["pieces"]], [int(bank)], [int(combo)]
    )
    expected = np.zeros(40, dtype=np.uint16)
    expected[-len(bottom) :] = bottom
    native = next(
        i for i, path in enumerate(rollout.keys) if tuple(path[path != 11]) == keys
    )
    assert rollout.next_pieces[native].tolist() == _piece_ids(known)
    assert np.array_equal(rollout.boards[native], expected)
    assert rollout.effects[native].tolist() == [-1, -1, 0, 0, 0]
    lock = game.play(keys if played is None else played)
    assert lock.observation["pieces"].tolist() == _piece_ids(revealed)
    assert np.array_equal(
        lock.observation["board"][..., 0], (expected[-24:, None] >> np.arange(10)) & 1
    )
    assert (lock.bank, lock.lines, lock.attack, lock.died) == (-1, 0, 0, False)


@pytest.mark.parametrize(
    ("seed", "second_bag", "empty_swap", "occupied_swap", "new_episode"),
    [
        (5, "ZISJTOL", "IOLJSZZ", "LIJSZZI", "LNJTSOI"),
        (42, "IJZLOST", "IOLJSZI", "LIJSZIJ", "LNTJIOS"),
    ],
)
def test_five_preview_bag_boundary_and_reset(
    seed, second_bag, empty_swap, occupied_swap, new_episode
):
    rng = TetrioRNG(seed)
    for _ in range(2):
        assert [piece.name for piece in rng.next_bag()] == list("OTILJSZ")
        assert [piece.name for piece in rng.next_bag()] == list(second_bag)
        rng.reset()

    game = MatchedEnv(seed, PressureLaw(), 4)
    assert game.public()["pieces"].tolist() == _piece_ids("ONTILJS")
    _assert_lock(game.fork(), (Keys.HARD_DROP,), "TNILJS?", "TNILJSZ", [48, 48])
    _assert_lock(
        game,
        (Keys.HOLD, Keys.HARD_DROP),
        "IOLJS??",
        empty_swap,
        [16, 56],
        played=(Keys.HOLD, Keys.HOLD, Keys.HARD_DROP),
    )
    _assert_lock(
        game,
        (Keys.HOLD, Keys.DAS_LEFT, Keys.HARD_DROP),
        empty_swap[2] + empty_swap[0] + empty_swap[3:] + "?",
        occupied_swap,
        [19, 59],
    )
    game.reset()
    assert game.public()["pieces"].tolist() == _piece_ids(new_episode)
    assert not game.public()["board"].any()


def test_same_type_hold_preserves_current_pose_and_queue():
    game = MatchedEnv(5, PressureLaw(), 2)
    game._hold_piece = PieceType.O
    _assert_lock(
        game,
        (Keys.DAS_LEFT, Keys.HARD_DROP),
        "TOILJS?",
        "TOILJSZ",
        [3, 3],
        played=(Keys.DAS_LEFT, Keys.HOLD, Keys.HARD_DROP),
    )
