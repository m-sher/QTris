import numpy as np
import pytest

from qtris.survival import controller as controller_module
from qtris.survival.controller import Controller
from qtris.survival.game import MatchedEnv, PressureLaw, serialize
from qtris.survival.imitation import (
    collect_imitation_episode,
    imitation_loss,
    make_imitation_train_step,
)
from qtris.survival.model import CandidateForecast, build_model


class _FirstCandidate:
    ranking = True

    def predict(self, inputs, deadline):
        count = int(inputs["mask"].sum())
        logits = -np.arange(count, dtype=np.float32)
        return CandidateForecast(
            np.zeros(count), np.zeros(count), np.zeros(count), logits
        )


def test_imitation_relabels_the_played_learner_state():
    game = MatchedEnv(5, PressureLaw(), 2)
    teacher = Controller()
    actor = Controller(_FirstCandidate())
    examples = list(collect_imitation_episode(actor, 5, 2))
    assert [lock for lock, _, _ in examples] == [0, 1]
    _, first_inputs, first_labels = examples[0]
    assert (
        first_labels["played_index"].item() != first_labels["imitation_target"].item()
    )
    assert actor._locks_seen == 2

    observation = game.public()
    for _, inputs, labels in examples:
        position = teacher.collect(observation)
        exact, _ = teacher.select_fallback(position)
        played = position.candidates[labels["played_index"].item()]
        assert position.candidates[labels["imitation_target"].item()] is exact
        assert inputs["mask"].sum() == len(position.candidates)
        np.testing.assert_array_equal(labels["teacher_keys"][0], serialize(exact.keys))
        np.testing.assert_array_equal(labels["played_keys"][0], serialize(played.keys))
        np.testing.assert_array_equal(
            inputs["board"][0, ..., 0], position.features.board
        )
        assert labels["teacher_board_cost"].item() == exact.board_cost
        assert labels["played_board_cost"].item() == played.board_cost
        teacher.commit(position, played)
        observation = game.play(labels["played_keys"][0]).observation
    assert first_inputs["state"][0, 2] == 0


def test_imitation_overflow_still_labels_every_candidate(monkeypatch):
    monkeypatch.setattr(controller_module, "CANDIDATE_CAPACITY", 1)
    actor = Controller(_FirstCandidate())
    _, inputs, labels = next(collect_imitation_episode(actor, 5, 1))
    assert inputs["mask"].all() and inputs["mask"].shape[1] > 1
    assert labels["imitation_target"].item() >= 1
    assert labels["rollout_reason"].item() == "candidate_capacity_fallback"
    np.testing.assert_array_equal(labels["teacher_keys"], labels["played_keys"])


def test_imitation_reports_unavailable_learner():
    class UnavailablePredictor:
        ranking = True

        def predict(self, inputs, deadline):
            return None

    actor = Controller(UnavailablePredictor())
    with pytest.raises(RuntimeError, match="Learner inference failed"):
        next(collect_imitation_episode(actor, 5, 1))


def test_imitation_loss_masks_padding_and_trains_with_variable_shapes():
    import tensorflow as tf

    labels = {"imitation_target": np.array([1], dtype=np.int32)}
    logits = np.array([[0.0, 1.0, 2.0, np.nan]], dtype=np.float32)
    mask = np.array([[True, True, True, False]])
    expected = np.log(np.exp(logits[0, :3]).sum()) - 1
    assert float(imitation_loss(logits, labels, mask)) == pytest.approx(expected)

    model = build_model(ranking=True)
    optimizer = tf.keras.optimizers.Adam(3e-4)
    train = make_imitation_train_step(model, optimizer)
    before = model.ranking.kernel.numpy().copy()
    examples = collect_imitation_episode(Controller(), 5, 2)
    _, inputs, labels = next(examples)
    first = train(inputs, labels)
    _, inputs, labels = next(examples)
    second = train(
        {name: np.repeat(value, 2, axis=0) for name, value in inputs.items()},
        {"imitation_target": np.repeat(labels["imitation_target"], 2)},
    )
    assert np.isfinite([float(first["loss"]), float(second["loss"])]).all()
    assert not np.array_equal(model.ranking.kernel.numpy(), before)
    assert len(optimizer.variables()) == 1 + 2 * len(model.trainable_variables)
