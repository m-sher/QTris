from types import SimpleNamespace

import numpy as np
import pytest
from TetrisEnv import PieceType
from TetrisEnv.Moves import Keys

from qtris.survival.controller import Controller
from qtris.survival.experiment import run_episode
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.learning import (
    HORIZON,
    Outcome,
    joint_bounds,
    targets,
)


class FixedPlacement:
    def __init__(self, *keys):
        self.keys = keys

    def reset(self):
        pass

    def decide(self, _observation):
        return SimpleNamespace(keys=self.keys, reason="fixed", used_inference=False)


def test_fixed_burst_through_executable_keys():
    game = MatchedEnv(1, PressureLaw(), 5)
    game._board[28:, 1:] = 1
    game._board[28, [4, 5, 6, 8, 9]] = 0
    game._board[29, [6, 8, 9]] = 0
    game._vis_board[:] = game._board
    game._active_piece = game._spawn_piece(PieceType.J)
    game._hold_piece = PieceType.I
    game._queue = [PieceType.O, PieceType.I, PieceType.L, PieceType.I, PieceType.Z]
    game._scorer._b2b = 0
    keys = [(3, 8, 10), (5, 10), (6, 4, 10), (1, 6, 4, 10), (6, 4, 10)]
    results = [game.play(sequence) for sequence in keys]
    assert [r.lines for r in results] == [0, 0, 4, 4, 4]
    assert [r.attack for r in results] == [0, 0, 5, 5, 7]
    assert [r.productive for r in results] == [0, 0, 5, 5, 7]
    assert sum(r.combo_uplift for r in results) == 1
    assert results[-1].bank == 3 and not game._board.any()


@pytest.mark.parametrize(
    ("bank", "break_chain", "died", "attack", "surge", "potential", "cashable"),
    [
        (3, False, False, 0, 0, 0, 0),
        (4, False, False, 0, 0, 4, 4),
        (4, True, False, 5, 4, 0, 0),
        (4, False, True, 0, 0, 4, 0),
    ],
)
def test_episode_reports_actual_attack_and_terminal_surge_separately(
    bank, break_chain, died, attack, surge, potential, cashable
):
    locks = 1 if died else 2
    game = MatchedEnv(1, PressureLaw(), locks)
    game._scorer._b2b = bank
    game._active_piece = game._spawn_piece(PieceType.I)
    keys = (Keys.HARD_DROP,)
    if break_chain:
        game._board[-1, [0, 1, 2, 7, 8, 9]] = 1
        game._board[-2, 9] = 1
        game._garbage_queue = [(2, 0, 1)]
    if died:
        game._board[-18:, 3] = 1
        game._garbage_queue = [(4, 0, 1)]
        keys = (Keys.DAS_RIGHT, Keys.HARD_DROP)
    game._vis_board[:] = game._board

    row = run_episode(FixedPlacement(*keys), game, locks)
    assert row["locks"] == locks and row["own_death"] == died
    assert row["terminal_bank"] == (-1 if break_chain else bank)
    assert row["productive_attack"] == row["productive_app"] == 0
    assert row["ordinary_attack"] == int(break_chain)
    assert row["surge_bonus"] == surge
    assert row["outgoing_attack_on_surge"] == (3 if break_chain else 0)
    assert row["realized_attack"] == attack and row["realized_app"] == attack / locks
    assert row["terminal_surge_potential"] == potential
    assert row["cashable_terminal_surge_potential"] == cashable
    assert row["realized_plus_cashable_app"] == (attack + cashable) / locks


def test_matched_forks_keep_hidden_streams_and_do_not_change_the_root():
    game = MatchedEnv(5, PressureLaw(1.0), 24)
    first, second = game.fork(), game.fork()
    initial = game.public()
    a = first.play((10,))
    b = second.play((1, 10))
    assert a.observation["pieces"][0] == initial["pieces"][2]
    assert b.observation["pieces"][0] == initial["pieces"][3]
    assert np.array_equal(a.observation["pieces"][3:], b.observation["pieces"][2:-1])
    assert first._garbage_queue == second._garbage_queue
    assert game._get_total_garbage() == 0 and not game._board.any()
    assert len(first._queue) == len(second._queue) == 5


@pytest.mark.parametrize("stop_reason", ["no_keys", "deadline"])
def test_unfinished_episode_reports_observed_bank_without_scoring_the_cap(
    monkeypatch, stop_reason
):
    clock = iter([1.0, 1.001, 2.0, 2.101 if stop_reason == "deadline" else 2.001])
    monkeypatch.setattr("qtris.survival.game.perf_counter", lambda: next(clock))
    game = MatchedEnv(1, PressureLaw(), 2)
    game._scorer._b2b = 4
    player = FixedPlacement(Keys.HARD_DROP)
    actions = iter([player.keys, () if stop_reason == "no_keys" else player.keys])
    player.decide = lambda obs: SimpleNamespace(
        keys=next(actions), used_inference=False, reason="fixed"
    )
    result = run_episode(player, game, 2)
    assert result["stop_reason"] == stop_reason
    assert not result["completed_cap"] and not result["own_death"]
    assert result["locks"] == 1
    assert result["terminal_surge_potential"] == 4
    assert result["cashable_terminal_surge_potential"] is None
    assert result["realized_plus_cashable_app"] is None


def test_censoring_masks_and_known_first_action_reward():
    game = MatchedEnv(1, PressureLaw(), HORIZON)
    policy = Controller()
    pos = policy.collect(game.public())
    rows = {0: Outcome(2, False, False, 0, 0), 1: Outcome(3, True, False, 0, 0)}
    labels = targets(pos, rows, True)
    assert labels["hazard_mask"].sum() == 5
    assert labels["hazard_target"][0, 1, 2]
    assert not labels["productive_mask"][0, 0] and labels["productive_mask"][0, 1]
    assert labels["activation_mask"].sum() == 1
    assert np.all(labels["productive_mask"][0, 2:] == 0)


def test_held_out_pressure_group_bounds():
    groups = ["pending", "no_pending"]
    records = {"pending": [(True, False)] * 128, "no_pending": []}
    result = joint_bounds(records, groups)
    assert result["pending"]["qualified"]
    assert not result["no_pending"]["qualified"]
    records["pending"] = [(False, False)] * 128
    assert not joint_bounds(records, groups)["pending"]["qualified"]


def test_activating_mini_single_counts_zero_base_combo_attack():
    from TetrisEnv.CLockPaths import enumerate_locks

    game = MatchedEnv(5, PressureLaw(), 1)
    rows = np.array([4, 0, 10, 1017, 8, 4, 0, 0])
    game._board[-8:] = (rows[:, None] >> np.arange(10)) & 1
    game._active_piece = game._spawn_piece(PieceType.T)
    game._scorer._combo = 3
    keys = next(
        lock[4]
        for lock in enumerate_locks(game._board, 6, False)
        if lock[:4] == (3, 1, 34, 1)
    )
    result = game.play(keys)
    assert result.bank == 0 and result.lines == 1
    assert result.productive == result.combo_uplift == 1


def test_matched_game_and_duel_agree_on_clear_cancellation_and_next_push():
    from TetrisEnv import PyTetris1v1Env

    from qtris.survival.game import serialize

    solo = MatchedEnv(15, PressureLaw(), 2)
    duel = PyTetris1v1Env(5, 50, None, 15, False, 14, 0)
    duel.reset()
    for side in (solo, duel._env1):
        side._active_piece = side._spawn_piece(PieceType.I)
        side._board[-4:, 1:] = 1
        side._vis_board[:] = side._board
        side._scorer._b2b = 2
        side._garbage_queue = [(2, 8, 1), (5, 3, 1)]
    for keys, remaining in [((6, 4, 10), [(1, 3, 1)]), ((10,), [])]:
        result = solo.play(keys)
        step = duel.step(np.concatenate((serialize(keys), serialize((10,)))))
        assert result.died == bool(step.is_last())
        assert result.productive == int(step.reward["attack"])
        assert solo._garbage_queue == duel._env1._garbage_queue == remaining
        for field in result.observation:
            np.testing.assert_array_equal(
                result.observation[field], step.observation[field]
            )
