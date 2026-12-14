import numpy as np
import pygame
import pytest
from TetrisEnv import Keys, PieceType, PyTetris1v1Env

from qtris.cli.demo import main
from qtris.demo.live_ui import LivePlayer
from qtris.demo.survival_first import _make_game
from qtris.search.washing_machine import WASH_MAX_KEYS, WashingMachine, orbit_frames
from qtris.survival.game import (
    MatchedEnv,
    PressureLaw,
    public_view,
    serialize,
    timed_choice,
)


@pytest.fixture
def env():
    game = MatchedEnv(1, PressureLaw(), 160, max_len=WASH_MAX_KEYS)
    yield game
    game.close()


def setup_orbit(env, piece, x, *, y=38):
    env._active_piece = env._spawn_piece(PieceType.O)
    env._hold_piece = piece
    env._board[y, x] = 1
    wall = x + (2 if piece == PieceType.J else -2)
    if 0 <= wall < 10:
        env._board[y - 2, wall] = 1


@pytest.mark.parametrize(
    "kind, x, turn, entry",
    [
        (PieceType.L, 3, Keys.CLOCKWISE, Keys.ANTICLOCKWISE),
        (PieceType.J, 5, Keys.ANTICLOCKWISE, Keys.CLOCKWISE),
    ],
)
def test_held_orbit_visits_all_four_footprints_twice(env, kind, x, turn, entry):
    setup_orbit(env, kind, x)
    decision = WashingMachine(depth=1, budget_ms=0).decide(env.public())
    assert decision.first_wash == 1
    lap = (turn, turn, Keys.SOFT_DROP, turn, Keys.SOFT_DROP, turn)
    assert decision.keys == (
        Keys.HOLD,
        entry,
        Keys.SOFT_DROP,
        turn,
        *lap,
        *lap,
        Keys.HARD_DROP,
    )
    before = env._board.copy()
    actual, frames = orbit_frames(env, decision.keys)
    assert actual == kind.value
    poses = [
        ("...", "..L", "LLL"),
        ("L..", "L..", "LL."),
        ("LLL", "L..", "..."),
        (".LL", "..L", "..L"),
    ]
    for i, cells in enumerate(frames):
        expected = poses[i % 4]
        if kind == PieceType.J:
            expected = [row[::-1] for row in expected]
        occupied = {
            (r + 37, c + x - 1)
            for r, row in enumerate(expected)
            for c, cell in enumerate(row)
            if cell == "L"
        }
        assert set(map(tuple, cells)) == occupied
    np.testing.assert_array_equal(env._board, before)
    lock = env.play(decision.keys)
    assert not lock.died and not lock.lines and not lock.attack
    assert env._hold_piece == PieceType.O
    before[tuple(frames[0].T)] = 1
    np.testing.assert_array_equal(env._board, before)


@pytest.mark.parametrize("piece", [PieceType.L, PieceType.J])
@pytest.mark.parametrize("x", range(1, 9))
def test_empty_hold_locks_under_every_center(env, piece, x):
    setup_orbit(env, piece, x)
    env._active_piece = env._spawn_piece(PieceType.T)
    env._hold_piece = PieceType.N
    env._queue[0] = piece
    choice, action, _ = timed_choice(
        WashingMachine(depth=1), env.public(), max_len=WASH_MAX_KEYS
    )
    assert choice.first_wash == 1 and choice.keys[0] == Keys.HOLD
    assert 17 <= len(choice.keys) <= 19
    assert action.shape == env.action_spec().shape == (19,)
    with pytest.raises(ValueError):
        serialize(choice.keys)
    kind, cells = orbit_frames(env, choice.keys)
    assert kind == piece.value
    np.testing.assert_array_equal(cells[0], cells[8])
    env.play(action)
    assert env._hold_piece == PieceType.T
    assert env._board[39, x - 1 : x + 2].all()


@pytest.mark.parametrize("piece,x", [(PieceType.L, 1), (PieceType.J, 7)])
def test_triangle_plays_full_orbit_with_only_public_previews(env, piece, x):
    setup_orbit(env, piece, x)
    player = WashingMachine(depth=1, budget_ms=0)
    observation = env._create_observation()
    observation["pieces"] = np.append(observation["pieces"][:7], [99, 98])
    original = observation["pieces"].copy()
    keys = player.triangle_keys(observation)
    np.testing.assert_array_equal(observation["pieces"], original)
    assert keys.shape == (19,)
    assert keys[0] == Keys.HOLD and keys[-1] == Keys.HARD_DROP
    kind, cells = orbit_frames(env, keys.tolist())
    assert kind == piece.value
    env.play(keys)
    assert env._board[tuple(cells[-1].T)].all()


def test_duel_plays_two_full_length_bottom_spin_clears():
    match = PyTetris1v1Env(5, 50, 2, WASH_MAX_KEYS, False, 17, 0)
    try:
        match.reset()
        actions = []
        sides = [(match._env1, PieceType.L, 1), (match._env2, PieceType.J, 7)]
        for board, piece, x in sides:
            setup_orbit(board, piece, x)
            board._board[39] = 1
            board._board[39, x - 1 : x + 2] = 0
            board._scorer._b2b = 2
            choice = WashingMachine(depth=1).decide(
                public_view(board._create_observation())
            )
            assert choice.first_wash == 1 and len(choice.keys) == 19
            actions.append(serialize(choice.keys, WASH_MAX_KEYS))
        combined = np.concatenate(actions)
        assert combined.shape == match.action_spec().shape == (38,)
        ts = match.step(combined)
        assert ts.reward["attack"] == ts.reward["opp_attack"] == 1
        for board, piece, x in sides:
            assert board._scorer._b2b == 3
            assert (
                board._board[39, x]
                and board._board[39, x + (1 if piece == PieceType.L else -1)]
            )
    finally:
        match.close()


def test_rejects_two_revolutions_ending_above_center(env):
    setup_orbit(env, PieceType.L, 4)
    env._active_piece = env._spawn_piece(PieceType.L)
    lap = (6, 9, 6, 6, 6, 9)
    top_lock = (Keys.ROTATE_180, Keys.SOFT_DROP, *lap, *lap, Keys.HARD_DROP)
    with pytest.raises(ValueError):
        orbit_frames(env, top_lock)
    env.play(top_lock)
    assert env._board[37, 3:6].all()
    assert not env._board[39, 3:6].any()


@pytest.mark.parametrize("obstruction", [None, (39, 3), (37, 4), (38, 2)])
def test_rejects_failed_kicks_and_obstructed_centers(env, obstruction):
    setup_orbit(env, PieceType.L, 3)
    if obstruction:
        env._board[obstruction] = 1
    else:
        env._board[36, 1] = 0
    choice = WashingMachine(depth=1).decide(env.public())
    assert not choice.first_wash
    assert choice.keys[-1] == Keys.HARD_DROP


def test_survival_preempts_orbit_before_large_push(env):
    setup_orbit(env, PieceType.L, 3, y=37)
    env._active_piece = env._spawn_piece(PieceType.I)
    env._board[39, :9] = 1
    player = WashingMachine(depth=1)
    assert player.decide(env.public()).first_wash == 1
    env._garbage_queue = [(18, 4, 1)]
    choice = player.decide(env.public())
    assert not choice.first_wash
    lock = env.play(choice.keys)
    assert lock.lines and not lock.died


def test_replans_after_pending_garbage_changes(env):
    setup_orbit(env, PieceType.J, 5)
    player = WashingMachine(depth=1)
    observation = env.public()
    choice = player.decide(observation)
    assert choice.first_wash == 1
    env._garbage_queue = [(6, 4, 1)]
    recovery = player.decide(env.public())
    assert recovery.recovering and recovery.first_wash == 0
    env._garbage_queue.clear()
    assert player.decide(env.public()) == choice


@pytest.mark.parametrize("clear", [True, False])
def test_tall_stack_only_finishes_a_machine_that_clears(env, clear):
    setup_orbit(env, PieceType.L, 3, y=31)
    env._board[33:, :9] = 1
    if clear:
        env._board[32, :] = 1
        env._board[32, 2:5] = 0
    player = WashingMachine(depth=1, budget_ms=0)
    choice = player.decide(env.public())
    assert choice.first_wash == int(clear)
    if clear:
        orbit_frames(env, choice.keys)
        lock = env.play(choice.keys)
        assert lock.lines == 1 and not lock.died


@pytest.mark.parametrize("pending", [0, 5])
def test_bridge_clear_spends_bank_to_release_center(env, pending):
    env._active_piece = env._spawn_piece(PieceType.J)
    env._hold_piece = PieceType.L
    env._queue[0] = PieceType.O
    env._scorer._b2b = 4
    if pending:
        env._garbage_queue = [(pending, 4, 1)]
    env._board[35:38, 1] = 1
    env._board[38:40] = 1
    env._board[38, 3:6] = 0
    env._board[39, 2:5] = 0
    player = WashingMachine(depth=2, budget_ms=0)
    build = player.decide(env.public())
    assert build.first_wash == 2
    lock = env.play(build.keys)
    assert lock.broke and lock.bank == -1 and lock.attack == 5
    assert not env._garbage_queue
    np.testing.assert_array_equal(
        env._board[37:40, 2:5], [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    )
    orbit = player.decide(lock.observation)
    assert orbit.first_wash == 1 and orbit.keys[0] == Keys.HOLD
    orbit_frames(env, orbit.keys)
    finish = env.play(orbit.keys)
    assert not finish.died and finish.lines == 1 and finish.bank == 0


def test_builds_a_staggered_bridge_and_kick_guide(env):
    env._active_piece = env._spawn_piece(PieceType.J)
    env._hold_piece = PieceType.N
    env._queue[:3] = [PieceType.L, PieceType.L, PieceType.J]
    env._board[38, [0, 1, 8, 9]] = 1
    env._board[39, [0, 1, 2, 6, 8, 9]] = 1
    for remaining in range(4, 0, -1):
        player = WashingMachine(depth=remaining, budget_ms=0)
        choice = player.decide(env.public())
        assert choice.first_wash == remaining
        if remaining == 1:
            orbit_frames(env, choice.keys)
        lock = env.play(choice.keys)
        assert not lock.died
    assert lock.lines == 1


def test_constructs_from_empty_and_rebuilds_late_in_game(env):
    player = WashingMachine(budget_ms=0)
    completed = []
    forecasts = []
    observation = env.public()
    for step in range(1, 121):
        decision = player.decide(observation)
        forecasts.append(decision.first_wash)
        assert decision.depth in (5, 6)
        if decision.first_wash == 1:
            orbit_frames(env, decision.keys)
            completed.append(step)
        lock = env.play(decision.keys)
        assert not lock.died
        observation = lock.observation
    assert any(forecasts[i : i + 4] == [4, 3, 2, 1] for i in range(117))
    assert len(completed) >= 4 and completed[-1] > 90


def test_demo_plays_orbit_before_single_lock(env):
    pygame.font.init()
    setup_orbit(env, PieceType.L, 3)
    player = LivePlayer("Player", None, "Washing Machine")
    live = _make_game(
        env,
        (WashingMachine(depth=1),),
        (player,),
        (env,),
        [env.public()],
        1,
        washing=True,
    )
    for i in range(9):
        assert live.advance() is None
        assert live.animating and env._step_num == 0
        assert f"{i}/8" in live.detail
    assert live.advance() == "Lock limit reached"
    assert not live.animating and env._step_num == 1
    assert "Machines 1" in live.detail


@pytest.mark.parametrize("mode", ["single", "1v1"])
def test_demo_cli_runs_without_checkpoint(monkeypatch, mode):
    pygame.font.init()
    games = []

    def play(title, size, open_game, **kwargs):
        with open_game((None, None)) as live:
            assert live.canvas.get_size() == size
            assert len(live.players) == (2 if mode == "1v1" else 1)
            assert live.advance()
            games.append(live.detail)

    monkeypatch.setattr("qtris.demo.survival_first.run_live", play)
    main(["--controller", "washing-machine", "--mode", mode, "--max-game-steps", "1"])
    assert len(games) == 1 and games[0].startswith("Machines 0")
