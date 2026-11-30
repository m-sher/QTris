"""Imitate the exact fallback on zero-garbage trajectories."""

from random import Random
from time import perf_counter

import numpy as np

from .game import MatchedEnv, PressureLaw, serialize
from .model import CANDIDATE_INPUTS, INPUT_SPECS, pack_inputs


def _imitation_example(position, teacher, played, action, reason):
    indices = {candidate.keys: i for i, candidate in enumerate(position.candidates)}
    inputs = pack_inputs(
        position.features,
        position.history,
        (candidate.after for candidate in position.candidates),
        capacity=len(position.candidates),
    )
    return inputs, {
        "imitation_target": np.array([indices[teacher.keys]], dtype=np.int32),
        "teacher_keys": serialize(teacher.keys)[None, :],
        "teacher_board_cost": np.array([teacher.board_cost], dtype=np.float32),
        "played_index": np.array([indices[played.keys]], dtype=np.int32),
        "played_keys": action[None, :],
        "played_board_cost": np.array([played.board_cost], dtype=np.float32),
        "rollout_reason": np.array([reason]),
    }


def collect_imitation_episode(
    controller, seed, roots, stride=1, teacher_probability=0.0
):
    """Label visited states with the exact teacher while executing the mixed policy."""
    if roots < 1 or stride < 1 or not 0 <= teacher_probability <= 1:
        raise ValueError(
            "Expected positive roots and stride and a probability in [0, 1]"
        )
    game = MatchedEnv(seed, PressureLaw(), roots * stride)
    rng = Random(f"qtris-imitation-v1/{seed}")
    controller.reset()
    observation = game.public()
    for lock in range(roots * stride):
        position = controller.collect(observation)
        if not position.coverage_complete or position.observation.pending:
            raise RuntimeError(f"Incomplete zero-garbage action set at lock {lock}")
        teacher, exact_reason = controller.select_fallback(position)
        if teacher is None:
            return
        played, reason = teacher, "teacher"
        predictor = controller.predictor
        if predictor is not None and rng.random() >= teacher_probability:
            should_predict, reason = controller.inference_admission(
                position, exact_reason
            )
            if should_predict:
                forecast = predictor.predict(position.inputs, perf_counter() + 5)
                if forecast is None:
                    raise RuntimeError(
                        f"Learner inference failed at seed {seed}, {lock=}"
                    )
                played, reason = controller._select(position, forecast)
                if played is None:
                    raise RuntimeError(
                        f"Learner produced no action at seed {seed}, {lock=}"
                    )
        controller.commit(position, played)
        action = serialize(played.keys)
        result = game.play(action)
        if lock % stride == 0:
            inputs, labels = _imitation_example(
                position, teacher, played, action, reason
            )
            yield lock, inputs, labels
        if result.died:
            return
        observation = result.observation


def _masked_logits(logits, candidate_mask):
    import tensorflow as tf

    return tf.where(candidate_mask, logits, -np.inf)


def imitation_loss(logits, labels, candidate_mask):
    """Average exact-action cross-entropy over the legal candidates at each root."""
    import tensorflow as tf

    target = tf.cast(labels["imitation_target"], tf.int32)
    tf.debugging.assert_equal(
        tf.gather(candidate_mask, target, batch_dims=1),
        True,
        message="Imitation target must be a legal candidate",
    )
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=target, logits=_masked_logits(logits, candidate_mask)
    )
    return tf.reduce_mean(losses)


def make_imitation_train_step(model, optimizer):
    """Compile an imitation update with variable batch sizes and candidate counts."""
    import tensorflow as tf

    variables = model.trainable_variables
    optimizer.build(variables)
    specs = {
        name: tf.TensorSpec(
            (None, None, *shape[2:])
            if name in CANDIDATE_INPUTS
            else (None, *shape[1:]),
            dtype,
        )
        for name, (shape, dtype) in INPUT_SPECS.items()
    }

    @tf.function(input_signature=(specs, tf.TensorSpec((None,), tf.int32)))
    def step(inputs, target):
        mask = inputs["mask"]
        with tf.GradientTape() as tape:
            logits = model(inputs, training=True)["ranking_logits"]
            loss = imitation_loss(logits, {"imitation_target": target}, mask)
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(
            (gradient, variable)
            for gradient, variable in zip(gradients, variables, strict=True)
            if gradient is not None
        )
        predicted = tf.argmax(
            _masked_logits(logits, mask), axis=1, output_type=tf.int32
        )
        accuracy = tf.reduce_mean(tf.cast(predicted == target, tf.float32))
        return {"loss": loss, "accuracy": accuracy}

    def train_step(inputs, labels):
        return step(inputs, labels["imitation_target"])

    return train_step
