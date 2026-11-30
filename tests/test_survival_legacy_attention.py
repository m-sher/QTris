from dataclasses import replace
from threading import Event
from time import perf_counter

import numpy as np

from qtris.data.placement_features import encode_placement_features
from qtris.survival import legacy_attention
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.model import CandidateForecast


def test_legacy_controller_preserves_raw_policy_order_and_exact_admission(monkeypatch):
    class Predictor:
        def predict(self, inputs, _deadline):
            requests.append(inputs)
            empty = np.zeros(3)
            return CandidateForecast(empty, empty, empty, np.array([0.0, 5.0, 9.0]))

    requests = []
    bot = legacy_attention.LegacyAttentionController(Predictor())
    public = MatchedEnv(5, PressureLaw(), 1).public()
    position = bot.collect(public)
    first, second, third = position.candidates[:3]
    first = replace(first, b2b_bounds=(0, 0), possibly_dies=False)
    second = replace(second, b2b_bounds=(-1, -1), possibly_dies=False)
    third = replace(third, possibly_dies=True)
    position = replace(position, candidates=(first, second, third), fallback=first)
    monkeypatch.setattr(bot, "collect", lambda *_args, **_kwargs: position)

    decision = bot.decide(public)
    assert decision.candidate is second and decision.used_inference
    board, pieces, stats, placements, mask = requests[0]
    np.testing.assert_array_equal(board[0], public["board"])
    np.testing.assert_array_equal(pieces[0], public["pieces"])
    np.testing.assert_array_equal(stats[0], public["b2b_combo_garbage"])
    assert placements.shape == (1, 128, 18)
    assert mask[0, :3].all() and not mask[0, 3:].any()
    assert all(not array.flags.writeable for array in requests[0])
    active, hold, preview = public["pieces"][:3]
    for i, candidate in enumerate(position.candidates):
        piece = (hold or preview) if candidate.is_hold else active
        np.testing.assert_array_equal(
            placements[0, i],
            encode_placement_features(
                piece, *candidate.placement, candidate.is_hold, 39
            ),
        )
    assert isinstance(bot.fork(), legacy_attention.LegacyAttentionController)

    position = replace(position, coverage_complete=False)
    decision = bot.decide(public)
    assert decision.candidate is first and not decision.inference_attempted
    assert len(requests) == 1


def test_attention_worker_ignores_results_beyond_their_deadline(monkeypatch):
    started, release = Event(), Event()

    def logits(network, _inputs):
        if network == "slow":
            started.set()
            assert release.wait(2)
        return np.full(128, 7.0 if network == "fresh" else 3.0, dtype=np.float32)

    monkeypatch.setattr(legacy_attention, "attention_logits", logits)
    mask = np.zeros((1, 128), dtype=bool)
    mask[0, :3] = True
    with legacy_attention.AttentionWorker(("warmup",)) as worker:
        try:
            assert worker.predict("slow", (mask,), perf_counter() + 0.02) is None
            assert started.wait(1)
            assert worker.predict("fresh", (mask,), perf_counter() + 1) is None
        finally:
            release.set()
        worker._request.result(timeout=1)
        result = worker.predict("fresh", (mask,), perf_counter() + 1)
        np.testing.assert_array_equal(result.ranking_logits, [7.0, 7.0, 7.0])


def test_ranked_hold_executes_empty_hold_and_occupied_swap():
    from TetrisEnv.Moves import Keys

    class HoldPredictor:
        def predict(self, inputs, _deadline):
            placements, mask = inputs[-2:]
            scores = placements[0, mask[0], 17]
            zero = np.zeros_like(scores)
            return CandidateForecast(zero, zero, zero, ranking_logits=scores)

    game = MatchedEnv(42, PressureLaw(), 5)
    player = legacy_attention.LegacyAttentionController(HoldPredictor())
    before = game.public()
    for empty_hold in (True, False):
        active, held, *queue = before["pieces"]
        assert (held == 0) == empty_hold
        decision = player.decide(before)
        assert decision.used_inference and decision.candidate.is_hold
        assert decision.keys[0] == Keys.HOLD and decision.keys.count(Keys.HOLD) == 1
        after = game.play(decision.keys).observation
        assert after["pieces"][1] == active
        assert after["pieces"][0] == queue[int(empty_hold)]
        np.testing.assert_array_equal(
            decision.candidate.pre_push_board[-24:], after["board"][..., 0]
        )
        before = after
