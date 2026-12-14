import numpy as np
import pytest
from TetrisEnv.Moves import Keys
from TetrisEnv.Pieces import PieceType
from TetrisEnv.PyTetris1v1Env import PyTetris1v1Env

from qtris.survival.game import MatchedEnv, PressureLaw, serialize


@pytest.mark.parametrize("auto_reset", [True, False])
def test_duel_deaths_include_garbage_and_reset_with_the_round(auto_reset):
    match = PyTetris1v1Env(5, 50, None, 15, False, 1, 0)
    match.reset()
    match._env2._garbage_queue = [(40, 3, 1)]
    actions = np.tile(serialize((Keys.HARD_DROP,)), 2)
    assert match.step(actions).is_last()
    assert match.last_deaths == (False, True)
    fresh = match.step(actions) if auto_reset else match.reset()
    assert fresh.is_first()
    assert match.last_deaths == (False, False)


@pytest.mark.parametrize("cancelled", [3, 4])
def test_only_remaining_surge_rows_delay_the_next_attack(cancelled):
    match = PyTetris1v1Env(5, 50, None, 15, False, 1, 0)
    match.reset()
    sender, receiver = match._env1, match._env2
    sender._scorer._b2b = 4
    sender._active_piece = sender._spawn_piece(PieceType.I)
    sender._board[-1, [0, 1, 2, 7, 8, 9]] = 1
    sender._board[-2, 9] = 1
    sender._vis_board[:] = sender._board
    sender._garbage_queue = [(cancelled, 5, 1)]
    drop = serialize((Keys.HARD_DROP,))
    actions = np.tile(drop, 2)

    move = match.step(actions)
    assert move.reward["attack"] == 5
    assert move.reward["net_attack"] == 5 - cancelled
    assert [rows for rows, _, _ in receiver._garbage_queue] == [1] * (5 - cancelled)
    receiver._receive_attack(2, 8, False)
    for _ in range(5 - cancelled):
        match.step(actions)
    match.step(actions)
    assert receiver._garbage_queue == []
    assert receiver._garbage_pushed_rows == 7 - cancelled
    assert np.all(receiver._board[-2:, 8] == 0)
    assert receiver._board[-2:].sum() == 18


def test_large_surge_preserves_board_dimensions_and_tops_out_on_arrival():
    game = MatchedEnv(1, PressureLaw(), 1)
    game._receive_attack(127, 3, True)
    assert game._get_total_garbage() == 127
    result = game.play((Keys.HARD_DROP,))
    assert result.died
    assert game._garbage_pushed_rows == 43
    assert game._get_total_garbage() == 84
    assert game._vis_board.shape == game._board.shape == (40, 10)
    assert np.all(game._board[:, 3] == 0)
    assert game._board.sum() == 360
    game.reset()
    assert game._board.shape == (40, 10) and not game._board.any()


def test_open_ended_and_capped_pressure_match_across_forks_and_reset():
    seed = 915569661
    law = PressureLaw(0.15)
    live = MatchedEnv(seed, law, None)
    capped = MatchedEnv(seed, law, 6)
    games = [live, capped]
    pending = [[], [(4, 9)], [], [(4, 3)], [(1, 1)], [(4, 7)]]
    for index, expected in enumerate(pending):
        if index == 3:
            games.append(live.fork())
        for game in games:
            game.play((Keys.HARD_DROP,))
            assert [(rows, hole) for rows, hole, _ in game._garbage_queue] == expected
            np.testing.assert_array_equal(game._board, live._board)
    for game in games:
        game.reset()
        game.play((Keys.HARD_DROP,))
        game.play((Keys.HARD_DROP,))
        assert [(n, col) for n, col, _ in game._garbage_queue] == [(4, 9)]
