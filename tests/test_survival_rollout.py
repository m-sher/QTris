import numpy as np
import pytest
from TetrisEnv.CSurvivalRollout import CSurvivalRollout
from TetrisEnv.Moves import Keys
from TetrisEnv.Pieces import PieceType

from qtris.survival.controller import Controller
from qtris.survival.game import MatchedEnv, PressureLaw


def test_rollout_batch_matches_controller_and_real_key_playback():
    games = [MatchedEnv(seed, PressureLaw(), 8) for seed in (0, 5, 42)]
    controllers = [Controller() for _ in games]
    for game, controller, locks in zip(games, controllers, (0, 3, 7), strict=True):
        for _ in range(locks):
            position = controller.collect(game.public())
            candidate, _ = controller.select_fallback(position)
            controller.commit(position, candidate)
            assert not game.play(candidate.keys).died

    positions = [
        controller.collect(game.public())
        for controller, game in zip(controllers, games, strict=True)
    ]
    batch = CSurvivalRollout().enumerate(
        [position.features.board for position in positions],
        [position.observation.pieces for position in positions],
        [position.observation.b2b for position in positions],
        [position.observation.combo for position in positions],
    )

    for row, (game, position) in enumerate(zip(games, positions, strict=True)):
        assert position.coverage_complete
        members = range(batch.offsets[row], batch.offsets[row + 1])
        for i, candidate in zip(members, position.candidates, strict=True):
            keys = tuple(map(int, batch.keys[i][batch.keys[i] != 11]))
            assert keys == candidate.keys
            assert tuple(batch.moves[i]) == (candidate.is_hold, *candidate.placement)
            assert tuple(batch.effects[i]) == (
                candidate.b2b_bounds[0],
                candidate.after.scalars[1],
                candidate.after.scalars[5],
                candidate.attack_bounds[0],
                candidate.certainly_dies,
            )
            assert batch.board_cost[i] == candidate.board_cost
            assert np.array_equal(batch.next_pieces[i], candidate.after.pieces)
            unpacked = (batch.boards[i, :, None] >> np.arange(10)) & 1
            assert np.array_equal(unpacked, candidate.pre_push_board)

        for i in (members.start, members.stop - 1):
            branch = game.fork()
            played = branch.play(batch.keys[i].astype(np.int64))
            assert tuple(batch.effects[i]) == (
                played.bank,
                played.observation["b2b_combo_garbage"][1],
                played.lines,
                played.attack,
                played.died,
            )
            unpacked = (batch.boards[i, -24:, None] >> np.arange(10)) & 1
            assert np.array_equal(unpacked, played.observation["board"][..., 0] != 0)


def _play_boundary(
    board,
    piece,
    keys,
    *,
    dies,
    holes=0,
    lines=0,
    attack=0,
    bank=4,
    initially_topped_out=False,
):
    game = MatchedEnv(88, PressureLaw(), 1)
    game._board[:] = board
    game._vis_board[:] = board
    game._active_piece = game._spawn_piece(piece)
    game._scorer._b2b = 4
    public = game.public()
    batch = CSurvivalRollout().enumerate([board], [public["pieces"]], [4], [-1])
    index = next(
        i
        for i, candidate in enumerate(batch.keys)
        if tuple(candidate[candidate != Keys.PAD]) == keys
    )
    assert game._get_holes(board) <= 50
    assert game._is_top_out(board) == initially_topped_out
    played = game.play(keys)
    assert (played.died, played.lines, played.attack, played.bank) == (
        dies,
        lines,
        attack,
        bank,
    )
    assert game._get_holes(game._board) == holes
    assert tuple(batch.effects[index]) == (
        bank,
        0 if lines else -1,
        lines,
        attack,
        dies,
    )
    unpacked = (batch.boards[index, :, None] >> np.arange(10)) & 1
    np.testing.assert_array_equal(unpacked, game._board)


@pytest.mark.parametrize(("height", "dies"), [(34, False), (35, True)])
def test_live_and_native_height_cap(height, dies):
    board = np.zeros((40, 10), np.uint8)
    # Initialize the side column at the cutoff. The lock in the middle leaves its
    # height unchanged and isolates the cap check from spawn-envelope collisions.
    board[-height:, 0] = 1
    _play_boundary(
        board, PieceType.I, (Keys.HARD_DROP,), dies=dies, initially_topped_out=dies
    )


@pytest.mark.parametrize(
    ("moves", "dies"),
    [
        ((Keys.DAS_RIGHT, Keys.TAP_LEFT), False),
        ((Keys.TAP_RIGHT, Keys.TAP_RIGHT), True),
    ],
)
def test_live_and_native_spawn_edge(moves, dies):
    board = np.zeros((40, 10), np.uint8)
    board[20:, 7] = 1
    _play_boundary(board, PieceType.O, (*moves, Keys.HARD_DROP), dies=dies)


@pytest.mark.parametrize(("holes", "dies"), [(50, False), (51, True)])
def test_live_and_native_enclosed_hole_cap(holes, dies):
    board = np.zeros((40, 10), np.uint8)
    board[29:40, [0, 7]] = 1
    board[29, [1, 6]] = 1
    board[30, 1 : 1 + 54 - holes] = 1
    board[39, :8] = 1
    _play_boundary(
        board, PieceType.I, (Keys.TAP_LEFT, Keys.HARD_DROP), dies=dies, holes=holes
    )


@pytest.mark.parametrize(
    ("gap", "side", "rotation"),
    [(0, Keys.DAS_LEFT, Keys.CLOCKWISE), (9, Keys.DAS_RIGHT, Keys.ANTICLOCKWISE)],
)
def test_live_and_native_t_mini_at_both_walls(gap, side, rotation):
    board = np.zeros((40, 10), np.uint8)
    board[39, :] = 1
    board[39, gap] = 0
    _play_boundary(
        board,
        PieceType.T,
        (side, Keys.SOFT_DROP, rotation, Keys.HARD_DROP),
        dies=False,
        lines=1,
        attack=1,
        bank=5,
    )
