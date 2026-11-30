from dataclasses import replace

import numpy as np
import pytest

from qtris.survival import controller as controller_module
from qtris.survival.controller import Controller
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.model import CANDIDATE_CAPACITY, CandidateForecast


def _game(seed=5):
    return MatchedEnv(seed, PressureLaw(), 8)


def test_observation_gate_ignores_private_paths_and_future_bag():
    games = [_game(5), _game(42)]
    controllers = [Controller(), Controller()]
    observations = [game.public() for game in games]
    for key in observations[0]:
        assert np.array_equal(observations[0][key], observations[1][key])

    class ForbiddenField:
        def __array__(self, *args, **kwargs):
            raise AssertionError("Read a field outside the public allowlist")

    for observation in observations:
        observation["sequences"] = ForbiddenField()
        observation["cand_scores"] = ForbiddenField()
        observation["opponent"] = ForbiddenField()

    positions = [bot.collect(obs) for bot, obs in zip(controllers, observations)]
    for key in positions[0].inputs:
        assert np.array_equal(positions[0].inputs[key], positions[1].inputs[key])
    assert controllers[0].fork().decide(observations[0]).keys == (
        controllers[1].fork().decide(observations[1]).keys
    )

    subsequent = []
    for game, bot, position in zip(games, controllers, positions):
        candidate = next(
            candidate for candidate in position.candidates if candidate.keys == (1, 10)
        )
        assert candidate.after.pieces[-2:].tolist() == [-1, -1]
        bot.commit(position, candidate)
        draw = game.play(candidate.keys)
        updated = bot.collect(draw.observation)
        assert updated.history[-1][5:7].tolist() == list(
            updated.observation.pieces[-2:]
        )
        assert updated.coverage_complete
        subsequent.append(updated)
    assert subsequent[0].observation.pieces[-1] != subsequent[1].observation.pieces[-1]


def test_equal_active_and_preview_preserve_empty_hold_alternative():
    raw = _game().public()
    raw["pieces"] = raw["pieces"].copy()
    raw["pieces"][2] = raw["pieces"][0]
    position = Controller(from_reset=False).collect(raw)
    no_hold = next(
        candidate for candidate in position.candidates if candidate.keys == (10,)
    )
    put_in_hold = next(
        candidate for candidate in position.candidates if candidate.keys == (1, 10)
    )
    assert put_in_hold.placement == no_hold.placement
    assert put_in_hold.after.pieces[1] == raw["pieces"][0]
    assert put_in_hold.after.pieces[-2:].tolist() == [-1, -1]
    assert no_hold.after.pieces[-2] != -1


def test_equal_pending_totals_keep_garbage_push_conditional():
    games = [_game(), _game()]
    games[0]._garbage_queue = [(1, 0, 1), (4, 0, 1)]
    games[1]._garbage_queue = [(5, 0, 1)]
    controllers = [Controller(), Controller()]
    decisions = [bot.decide(game.public()) for bot, game in zip(controllers, games)]
    assert decisions[0].keys == decisions[1].keys
    assert (
        decisions[0].candidate.push_bounds
        == decisions[1].candidate.push_bounds
        == (1, 5)
    )

    for bot, game, choice, rows in zip(controllers, games, decisions, (1, 5)):
        landed = game.play(choice.keys)
        position = bot.collect(landed.observation)
        assert position.history[-1][3:5].tolist() == [rows, rows]
        assert position.coverage_complete
        assert np.array_equal(position.features.board, game._board)


def test_known_single_packet_law_reconstructs_oldest_push():
    game = MatchedEnv(5, PressureLaw(1.0), 5)
    bot = Controller(single_packet_limit=4)
    for _ in range(5):
        position = bot.collect(game.public())
        actual = tuple(rows for rows, _, _ in game._garbage_queue)
        assert position.pending_packets == actual
        if actual:
            nonclears = [c for c in position.candidates if not c.after.scalars[5]]
            assert nonclears and all(
                c.push_bounds == (actual[0], actual[0]) for c in nonclears
            )
        move, _ = bot.select_fallback(position)
        assert move is not None
        bot.commit(position, move)
        assert not game.play(move.keys).died


def test_partial_board_preserves_pc_and_ordinary_clear_possibilities():
    raw = _game().public()
    raw["pieces"] = np.array([4, 0, 6, 1, 3, 2, 5])
    raw["b2b_combo_garbage"] = np.array([3, -1, 0])
    raw["board"] = raw["board"].copy()
    raw["board"][-2:] = 1
    raw["board"][-2:, 4:6] = 0
    bot = Controller(from_reset=False)
    position = bot.collect(raw)
    center = next(
        candidate for candidate in position.candidates if candidate.keys == (10,)
    )
    assert not position.coverage_complete
    assert center.attack_bounds == (2, 6)
    assert center.productive_bounds == (0, 6)
    assert center.immediate_productive is None
    assert not center.is_keep and not center.breaks
    assert bot.decide(raw).candidate.is_keep


def _gate_fixture():
    bot = Controller(profile={"forecast_groups": ["no_pending"], "risk_margin": 0.05})
    position = bot.collect(_game().public())
    keep, second, spend = position.candidates[:3]
    spend = replace(spend, is_keep=False, breaks=True)
    position = replace(
        position,
        observation=replace(position.observation, b2b=0),
        candidates=(keep, second, spend),
        fallback=keep,
    )
    return bot, position


def _forecast(risk):
    return CandidateForecast(np.asarray(risk), np.zeros(3), np.zeros(3))


def test_forecast_rescue_compares_every_keep_and_respects_profile():
    bot, position = _gate_fixture()
    chosen, reason = bot._select(position, _forecast([0.50, 0.60, 0.05]))
    assert (chosen.keys, reason) == (position.candidates[2].keys, "forecast_rescue")

    for unresolved in (
        _forecast([0.50, 0.12, 0.05]),
        _forecast([0.50, float("nan"), 0.05]),
    ):
        chosen, reason = bot._select(position, unresolved)
        assert chosen.is_keep and reason == "keep"
    chosen, reason = bot._select(
        replace(position, coverage_complete=False), _forecast([0.50, 0.60, 0.05])
    )
    assert chosen.is_keep and reason == "unresolved_keep"
    assert Controller()._select(position, _forecast([0.50, 0.60, 0.05]))[1] == "keep"


def test_unqualified_forecasts_rank_preserving_moves_by_mortality():
    _, position = _gate_fixture()
    safer = position.candidates[1]
    forecast = CandidateForecast(
        np.array([0.9, 0.2, 0.01]), np.zeros(3), np.array([20.0, 0.0, 40.0])
    )
    chosen, reason = Controller()._select(position, forecast)
    assert chosen.keys == safer.keys and reason == "keep"


def test_imitation_ranks_keeps_without_licensing_a_forecast_break():
    bot, position = _gate_fixture()
    _, preferred, spend = position.candidates
    forecast = CandidateForecast(
        np.array([0.5, 0.9, 0.01]),
        np.array([1.0, 0.0, 1.0]),
        np.array([20.0, 0.0, 40.0]),
        np.array([0.0, 1.0, 500.0]),
    )
    assert bot._select(position, forecast) == (preferred, "keep")
    assert bot._select(replace(position, candidates=(spend,)), forecast) == (
        spend,
        "forced_spend",
    )


def test_imitation_preserves_known_survival_and_immediate_activation():
    bot, position = _gate_fixture()
    first, second, third = position.candidates
    first = replace(first, possibly_dies=True, b2b_bounds=(0, 0))
    second = replace(second, b2b_bounds=(0, 0))
    third = replace(third, breaks=False, is_keep=True)
    position = replace(
        position,
        observation=replace(position.observation, b2b=-1),
        candidates=(first, second, third),
    )
    forecast = replace(_forecast([0.0, 0.0, 0.0]), ranking_logits=np.array([3, 1, 2]))
    assert bot._select(position, forecast) == (second, "inactive")
    second = replace(second, b2b_bounds=(-1, -1))
    assert bot._select(
        replace(position, candidates=(first, second, third)), forecast
    ) == (third, "inactive")


def test_imitation_capacity_falls_back_before_requesting_partial_scores(monkeypatch):
    class RankingPredictor:
        ranking = True

        def predict(self, inputs, deadline):
            raise AssertionError("Predicted a truncated candidate set")

    public = _game().public()
    bot = Controller(RankingPredictor())
    position = bot.collect(public)
    position = replace(
        position,
        candidates=(*position.candidates, *([position.fallback] * CANDIDATE_CAPACITY)),
    )
    monkeypatch.setattr(bot, "collect", lambda *_args, **_kwargs: position)
    selected = bot.decide(public)
    assert selected.candidate is position.fallback
    assert selected.reason == "candidate_capacity_fallback"
    assert not selected.inference_attempted


def test_forecast_license_expires_after_qualified_lock_window():
    _, position = _gate_fixture()
    bot = Controller(
        profile={"forecast_groups": ["no_pending"], "forecast_lock_limit": 1}
    )
    result = _forecast([0.50, 0.60, 0.05])
    assert bot._select(position, result)[1] == "forecast_rescue"
    clone = bot.fork()
    clone.commit(position, position.fallback)
    assert clone._select(position, result)[1] == "keep"
    assert bot._select(position, result)[1] == "forecast_rescue"
    clone.reset()
    assert clone._select(position, result)[1] == "forecast_rescue"


def test_immediate_rescue_and_forced_loss_are_distinct():
    bot, position = _gate_fixture()
    keep, second, spend = position.candidates
    first_dead = replace(keep, possibly_dies=True, certainly_dies=True)
    second_dead = replace(second, possibly_dies=True, certainly_dies=True)
    dead = replace(position, candidates=(first_dead, second_dead, spend), fallback=None)
    assert bot._select(dead, None)[1] == "immediate_rescue"
    assert bot._select(replace(dead, coverage_complete=False), None) == (
        None,
        "unresolved_no_action",
    )
    assert bot._select(replace(dead, candidates=(spend,)), None)[1] == "forced_spend"
    uncertain = replace(spend, possibly_dies=True)
    assert bot._select(replace(dead, candidates=(first_dead, uncertain)), None)[1] == (
        "uncertain_last_chance"
    )
    lost = replace(uncertain, certainly_dies=True)
    assert (
        bot._select(replace(dead, candidates=(first_dead, lost)), None)[1]
        == "forced_loss"
    )
    assert bot._select(replace(dead, candidates=()), None) == (
        None,
        "no_executable_move",
    )


def test_possible_death_under_pressure_does_not_license_spending():
    bot, position = _gate_fixture()
    keep, second, spend = position.candidates
    first_risky = replace(keep, possibly_dies=True)
    second_risky = replace(second, possibly_dies=True)
    under_pressure = replace(
        position,
        observation=replace(position.observation, pending=3),
        candidates=(first_risky, second_risky, spend),
        fallback=first_risky,
    )
    assert bot.select_fallback(under_pressure) == (first_risky, "keep")
    assert bot.select_fallback(
        replace(under_pressure, candidates=(keep, second_risky, spend), fallback=keep)
    ) == (keep, "keep")


@pytest.mark.parametrize("exhaust_before_inference", [False, True])
def test_deadline_returns_cached_executable_move(monkeypatch, exhaust_before_inference):
    game = _game()
    time = [0.0]

    class StalledForecaster:
        def predict(self, inputs, deadline):
            assert inputs["mask"].any()
            time[0] = deadline
            return None

    def slow_enumeration(*args):
        time[0] = 0.097
        return original(*args)

    original = controller_module.enumerate_locks
    monkeypatch.setattr(controller_module, "perf_counter", lambda: time[0])
    if exhaust_before_inference:
        monkeypatch.setattr(controller_module, "enumerate_locks", slow_enumeration)
    decision = Controller(StalledForecaster()).decide(game.public())
    assert decision.reason == "deadline_fallback"
    assert decision.inference_attempted is not exhaust_before_inference
    assert decision.coverage_complete is not exhaust_before_inference
    assert not decision.deadline_missed and not decision.used_inference
    assert not game.play(decision.keys).died


def test_unavailable_inference_reports_fallback():
    class BusyForecaster:
        def predict(self, inputs, deadline):
            return None

    public = _game().public()
    fallback = Controller().decide(public)
    busy = Controller(BusyForecaster()).decide(public)
    assert busy.keys == fallback.keys
    assert not busy.used_inference and busy.inference_attempted
    assert not fallback.used_inference and not fallback.inference_attempted
