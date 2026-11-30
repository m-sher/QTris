"""Candidate forecasts, masked training losses, and portable model weights."""

import hashlib
import json
import os
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

HORIZON = 24
CANDIDATE_CAPACITY = 128
HISTORY_LENGTH = 24
ROWS = 40
COLS = 10
PIECES = 7
SCALARS = 12
WIDTH = 32
HEADS = 4
HEAD_WIDTH = WIDTH // HEADS
TOKENS = ROWS + PIECES + 2
SCALAR_SCALE = np.asarray(
    [0.1, 0.25, 0.1, 0.1, 0.1, 0.25, 0.25, 0.1, 0.1, 1, 1, 1],
    dtype=np.float32,
)
HAZARD_BIAS = np.log(np.expm1(-np.log(0.95) / HORIZON))
FORMAT = "qtris-survival-v1"
RANKING_FORMAT = "qtris-survival-ranking-v1"

INPUT_SPECS = {
    "board": ((1, ROWS, COLS, 2), np.float32),
    "pieces": ((1, PIECES), np.int32),
    "state": ((1, SCALARS), np.float32),
    "history": ((1, HISTORY_LENGTH, SCALARS), np.float32),
    "history_mask": ((1, HISTORY_LENGTH), np.bool_),
    "afterboards": ((1, CANDIDATE_CAPACITY, ROWS, COLS, 2), np.float32),
    "afterpieces": ((1, CANDIDATE_CAPACITY, PIECES), np.int32),
    "candidates": ((1, CANDIDATE_CAPACITY, SCALARS), np.float32),
    "mask": ((1, CANDIDATE_CAPACITY), np.bool_),
}
CANDIDATE_INPUTS = ("afterboards", "afterpieces", "candidates", "mask")
AFTERSTATE_WIDTH = ROWS * COLS * 2 + PIECES * WIDTH + SCALARS
DENSE_SHAPES = {
    "row_token": (COLS * 2, WIDTH),
    "state_token": (SCALARS, WIDTH),
    "afterstate": (AFTERSTATE_WIDTH, WIDTH),
    "query": (WIDTH, WIDTH),
    "key": (WIDTH, WIDTH),
    "value": (WIDTH, WIDTH),
    "mix": (2 * WIDTH, WIDTH),
    "hazard": (WIDTH, HORIZON),
    "activation": (WIDTH, 1),
    "productive": (WIDTH, 1),
}
WEIGHT_SHAPES = {
    "piece_embedding.0": (9, WIDTH),
    "row_position.0": (ROWS, WIDTH),
    "piece_position.0": (PIECES, WIDTH),
    "history_token.0": (SCALARS, WIDTH),
    "history_token.1": (WIDTH, WIDTH),
    "history_token.2": (WIDTH,),
}
for _name, (_in_size, _out_size) in DENSE_SHAPES.items():
    WEIGHT_SHAPES[f"{_name}.0"] = (_in_size, _out_size)
    WEIGHT_SHAPES[f"{_name}.1"] = (_out_size,)
WEIGHT_LAYERS = tuple(dict.fromkeys(key.split(".")[0] for key in WEIGHT_SHAPES))
RANKING_WEIGHT_SHAPES = {**WEIGHT_SHAPES, "ranking.0": (WIDTH, 1), "ranking.1": (1,)}


@dataclass(frozen=True)
class PositionFeatures:
    board: np.ndarray
    known: np.ndarray
    pieces: np.ndarray
    scalars: np.ndarray


@dataclass(frozen=True)
class CandidateForecast:
    death_risk: np.ndarray
    activation: np.ndarray
    residual_attack: np.ndarray
    ranking_logits: np.ndarray | None = None


def _fill_position(board, pieces, scalars, position):
    known = np.asarray(position.known, dtype=bool)
    for value, shape in (
        (known, (ROWS, COLS)),
        (position.board, (ROWS, COLS)),
        (position.pieces, (PIECES,)),
        (position.scalars, (SCALARS,)),
    ):
        if np.shape(value) != shape:
            raise ValueError(f"Invalid position feature shape, expected {shape}")
    piece_ids = np.asarray(position.pieces, dtype=np.int32)
    state = np.asarray(position.scalars, dtype=np.float32)
    if np.any((piece_ids < -1) | (piece_ids > 7)) or not np.isfinite(state).all():
        raise ValueError("Invalid piece ID or scalar")
    board[..., 0] = np.asarray(position.board, dtype=bool) & known
    board[..., 1] = known
    pieces[:] = piece_ids
    scalars[:] = state


def pack_inputs(position, history, candidates, *, capacity=CANDIDATE_CAPACITY):
    """Pack one public position, its bounded history, and ordered candidate afterstates."""
    inputs = {
        key: np.zeros(
            (shape[0], capacity, *shape[2:]) if key in CANDIDATE_INPUTS else shape,
            dtype=dtype,
        )
        for key, (shape, dtype) in INPUT_SPECS.items()
    }
    _fill_position(
        inputs["board"][0], inputs["pieces"][0], inputs["state"][0], position
    )
    events = deque(history, maxlen=HISTORY_LENGTH)
    if events:
        values = np.asarray(events, dtype=np.float32)
        if values.shape != (len(events), SCALARS) or not np.isfinite(values).all():
            raise ValueError("Invalid public history")
        inputs["history"][0, : len(events)] = values
        inputs["history_mask"][0, : len(events)] = True
    for i, candidate in enumerate(candidates):
        if i == capacity:
            raise ValueError(f"Too many candidates, maximum is {capacity}")
        _fill_position(
            inputs["afterboards"][0, i],
            inputs["afterpieces"][0, i],
            inputs["candidates"][0, i],
            candidate,
        )
        inputs["mask"][0, i] = True
    return inputs


def build_model(*, ranking=False):
    """Build the Keras candidate forecaster."""
    import tensorflow as tf

    class SurvivalModel(tf.keras.Model):
        def __init__(self):
            super().__init__(name="survival")
            self.piece_embedding = tf.keras.layers.Embedding(
                9, WIDTH, name="piece_embedding"
            )
            self.row_position = tf.keras.layers.Embedding(
                ROWS, WIDTH, name="row_position"
            )
            self.piece_position = tf.keras.layers.Embedding(
                PIECES, WIDTH, name="piece_position"
            )
            self.history_token = tf.keras.layers.SimpleRNN(WIDTH, name="history_token")
            for name, (_, size) in DENSE_SHAPES.items():
                initializer = {"bias_initializer": "zeros"}
                if name == "hazard":
                    initializer = {
                        "kernel_initializer": "zeros",
                        "bias_initializer": tf.keras.initializers.Constant(HAZARD_BIAS),
                    }
                if name == "productive":
                    initializer["bias_initializer"] = tf.keras.initializers.Constant(-3)
                setattr(
                    self, name, tf.keras.layers.Dense(size, name=name, **initializer)
                )
            if ranking:
                self.ranking = tf.keras.layers.Dense(1, name="ranking")

        @staticmethod
        def visible_board(board):
            known = board[..., 1:2] > 0.5
            occupancy = tf.where(known, board[..., 0:1], 0.0)
            return tf.concat((occupancy, tf.cast(known, board.dtype)), axis=-1)

        @staticmethod
        def split_heads(tokens):
            batch, count = tf.shape(tokens)[0], tf.shape(tokens)[1]
            return tf.transpose(
                tf.reshape(tokens, (batch, count, HEADS, HEAD_WIDTH)), (0, 2, 1, 3)
            )

        def call(self, inputs, training=False):
            board = self.visible_board(inputs["board"])
            pieces = inputs["pieces"]
            batch = tf.shape(board)[0]
            rows = self.row_token(tf.reshape(board, (batch, ROWS, COLS * 2)))
            rows += self.row_position(tf.range(ROWS))
            ordered_pieces = self.piece_embedding(pieces + 1)
            ordered_pieces += self.piece_position(tf.range(PIECES))
            state = self.state_token(inputs["state"] * SCALAR_SCALE)
            history = self.history_token(
                inputs["history"] * SCALAR_SCALE,
                mask=inputs["history_mask"],
                training=training,
            )
            context = tf.concat(
                (rows, ordered_pieces, state[:, None, :], history[:, None, :]), axis=1
            )
            context_mask = tf.concat(
                (
                    tf.reduce_any(board[..., 1] > 0.5, axis=-1),
                    pieces >= 0,
                    tf.ones((batch, 1), dtype=tf.bool),
                    tf.reduce_any(inputs["history_mask"], axis=-1, keepdims=True),
                ),
                axis=1,
            )
            afterboards = self.visible_board(inputs["afterboards"])
            count = tf.shape(afterboards)[1]
            afterpieces = self.piece_embedding(inputs["afterpieces"] + 1)
            encoded = tf.concat(
                (
                    tf.reshape(afterboards, (batch, count, ROWS * COLS * 2)),
                    tf.reshape(afterpieces, (batch, count, PIECES * WIDTH)),
                    inputs["candidates"] * SCALAR_SCALE,
                ),
                axis=-1,
            )
            candidates = tf.math.tanh(self.afterstate(encoded))
            q = self.split_heads(self.query(candidates))
            k = self.split_heads(self.key(context))
            v = self.split_heads(self.value(context))
            attention = tf.matmul(q, k, transpose_b=True) / np.sqrt(HEAD_WIDTH)
            attention = tf.where(context_mask[:, None, None, :], attention, -1e9)
            attended = tf.matmul(tf.nn.softmax(attention, axis=-1), v)
            attended = tf.reshape(
                tf.transpose(attended, (0, 2, 1, 3)), (batch, count, WIDTH)
            )
            mixed = tf.math.tanh(self.mix(tf.concat((candidates, attended), -1)))
            valid = inputs["mask"]
            hazards = tf.where(valid[..., None], self.hazard(mixed), 0.0)
            activation = tf.where(valid, self.activation(mixed)[..., 0], 0.0)
            productive = tf.nn.softplus(self.productive(mixed)[..., 0])
            survival_logs = tf.reduce_sum(tf.math.log_sigmoid(-hazards), axis=-1)
            outputs = {
                "hazard_logits": hazards,
                "activation_logits": activation,
                "risk": tf.where(valid, -tf.math.expm1(survival_logs), 0.0),
                "activation": tf.where(valid, tf.math.sigmoid(activation), 0.0),
                "productive": tf.where(valid, productive, 0.0),
            }
            if ranking:
                outputs["ranking_logits"] = tf.where(
                    valid, self.ranking(mixed)[..., 0], 0.0
                )
            return outputs

    model = SurvivalModel()
    inputs = {
        key: np.zeros(shape, dtype=dtype) for key, (shape, dtype) in INPUT_SPECS.items()
    }
    for key in CANDIDATE_INPUTS:
        inputs[key] = inputs[key][:, :1]
    model(inputs)
    return model


def masked_losses(outputs, labels, candidate_mask):
    """Average each supervised loss over its observed and legal entries."""
    import tensorflow as tf

    def average(loss, mask):
        return tf.math.divide_no_nan(
            tf.reduce_sum(tf.where(mask, loss, 0.0)),
            tf.reduce_sum(tf.cast(mask, loss.dtype)),
        )

    def hazard_or_activation(key, logits, eligible):
        valid = tf.cast(labels[f"{key}_mask"], tf.bool) & eligible
        target = tf.where(valid, tf.cast(labels[f"{key}_target"], logits.dtype), 0.0)
        return average(
            tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=logits),
            valid,
        )

    legal = tf.cast(candidate_mask, tf.bool)
    hazard = hazard_or_activation("hazard", outputs["hazard_logits"], legal[..., None])
    activation = hazard_or_activation("activation", outputs["activation_logits"], legal)
    valid = tf.cast(labels["productive_mask"], tf.bool) & legal
    predicted = outputs["productive"]
    target = tf.where(valid, tf.cast(labels["productive_target"], predicted.dtype), 0.0)
    absolute_error = tf.abs(predicted - target)
    productive = average(
        tf.where(absolute_error < 1.0, 0.5 * absolute_error**2, absolute_error - 0.5),
        valid,
    )
    pair = tf.constant(0.0)
    if "pair_indices" in labels:
        declared = tf.cast(labels["pair_mask"], tf.bool)
        indices = tf.cast(labels["pair_indices"], tf.int32)
        in_range = (indices >= 0) & (indices < tf.shape(legal)[1])
        indices = tf.where(in_range & declared[..., None], indices, 0)
        valid = declared & tf.reduce_all(in_range, axis=-1)
        valid &= tf.reduce_all(tf.gather(legal, indices, batch_dims=1), axis=-1)
        valid &= indices[..., 0] != indices[..., 1]
        if "immediate_productive" in labels:
            predicted += tf.cast(labels["immediate_productive"], predicted.dtype)
        scores = tf.gather(predicted, indices, batch_dims=1)
        scores = tf.where(valid[..., None], scores, 0.0)
        pair = average(tf.nn.softplus(scores[..., 1] - scores[..., 0]), valid)
    return {
        "hazard": hazard,
        "activation": activation,
        "productive": productive,
        "pair": pair,
        "loss": hazard + activation + productive + pair,
    }


def train_step(model, optimizer, inputs, labels):
    """Update the forecaster from one batch of observed supervision."""
    import tensorflow as tf

    with tf.GradientTape() as tape:
        outputs = model(inputs, training=True)
        losses = masked_losses(outputs, labels, inputs["mask"])
    grads = tape.gradient(losses["loss"], model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return losses


@dataclass(frozen=True)
class Provenance:
    continuation_policy: str
    pressure_law: str
    horizon: int = HORIZON

    def __post_init__(self):
        if (
            not isinstance(self.continuation_policy, str)
            or not self.continuation_policy.strip()
            or not isinstance(self.pressure_law, str)
            or not self.pressure_law.strip()
            or type(self.horizon) is not int
            or self.horizon != HORIZON
        ):
            raise ValueError("Invalid survival model provenance")


@dataclass(frozen=True)
class ArtifactManifest:
    provenance: Provenance
    fingerprint: str
    ranking: bool = False


@dataclass(frozen=True)
class NumpyModel:
    manifest: ArtifactManifest
    weights: dict[str, np.ndarray]


def _fingerprint(weights, format_name):
    digest = hashlib.sha256(format_name.encode())
    for key in sorted(weights):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(weights[key], dtype="<f4").tobytes())
    return digest.hexdigest()


def _model_weights(model):
    layers = (*WEIGHT_LAYERS, "ranking") if hasattr(model, "ranking") else WEIGHT_LAYERS
    return {
        f"{name}.{i}": array
        for name in layers
        for i, array in enumerate(model.get_layer(name).get_weights())
    }


def _validate_weights(weights, shapes):
    if set(weights) != set(shapes) or any(
        array.shape != shapes[name]
        or array.dtype != np.float32
        or not np.isfinite(array).all()
        for name, array in weights.items()
    ):
        raise ValueError("Invalid survival model weights")


def _write_artifact(path, model, provenance, kind, extra=None, metadata=None):
    weights = _model_weights(model)
    ranking = hasattr(model, "ranking")
    format_name = RANKING_FORMAT if ranking else FORMAT
    _validate_weights(weights, RANKING_WEIGHT_SHAPES if ranking else WEIGHT_SHAPES)
    manifest = ArtifactManifest(provenance, _fingerprint(weights, format_name), ranking)
    profile = {
        "format": format_name,
        "kind": kind,
        "fingerprint": manifest.fingerprint,
        "provenance": asdict(provenance),
        **(metadata or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        unpublished = Path(temp.name)
        try:
            np.savez(temp, meta=json.dumps(profile), **weights, **(extra or {}))
            temp.close()
            os.replace(unpublished, path)
        finally:
            unpublished.unlink(missing_ok=True)
    return manifest


def _read_artifact(archive, kind=None, expected_provenance=None):
    try:
        meta = json.loads(archive["meta"].item())
        provenance = Provenance(**meta["provenance"])
        format_name = meta["format"]
        if (
            format_name not in (FORMAT, RANKING_FORMAT)
            or meta["kind"] not in ("inference", "checkpoint")
            or (kind is not None and meta["kind"] != kind)
        ):
            raise ValueError("Unsupported survival model artifact")
        ranking = format_name == RANKING_FORMAT
        shapes = RANKING_WEIGHT_SHAPES if ranking else WEIGHT_SHAPES
        weights = {key: archive[key] for key in shapes}
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Invalid survival model artifact") from error
    _validate_weights(weights, shapes)
    fingerprint = _fingerprint(weights, format_name)
    if fingerprint != meta.get("fingerprint"):
        raise ValueError("Survival artifact fingerprint does not match its weights")
    if expected_provenance is not None and provenance != expected_provenance:
        raise ValueError("Survival artifact provenance does not match")
    return NumpyModel(ArtifactManifest(provenance, fingerprint, ranking), weights), meta


def read_manifest(path, *, kind=None):
    """Read and verify the policy, pressure law, and model fingerprint."""
    with np.load(path, allow_pickle=False) as archive:
        model, _ = _read_artifact(archive, kind=kind)
    return model.manifest


def export_numpy(path, model, provenance):
    """Write a framework-free inference artifact."""
    return _write_artifact(path, model, provenance, "inference")


def load_numpy(path, expected_provenance=None):
    """Load and verify a framework-free inference artifact."""
    with np.load(path, allow_pickle=False) as archive:
        model, _ = _read_artifact(archive, "inference", expected_provenance)
    return model


def _optimizer_variables(model, optimizer):
    optimizer.build(model.trainable_variables)
    variables = optimizer.variables
    return variables() if callable(variables) else variables


def save_checkpoint(path, model, optimizer, provenance):
    """Write model and optimizer state in one checkpoint."""
    import tensorflow as tf

    variables = _optimizer_variables(model, optimizer)
    extra = {f"optimizer.{i}": v.numpy() for i, v in enumerate(variables)}
    metadata = {
        "optimizer": tf.keras.optimizers.serialize(optimizer),
        "optimizer_variables": len(variables),
    }
    return _write_artifact(path, model, provenance, "checkpoint", extra, metadata)


def restore_checkpoint(path, model, optimizer, expected_provenance):
    """Restore an exact model and optimizer checkpoint."""
    import tensorflow as tf

    with np.load(path, allow_pickle=False) as archive:
        loaded, meta = _read_artifact(archive, "checkpoint", expected_provenance)
        if loaded.manifest.ranking != hasattr(model, "ranking"):
            raise ValueError("Survival checkpoint ranking mode does not match")
        variables = _optimizer_variables(model, optimizer)
        if meta.get("optimizer") != tf.keras.optimizers.serialize(
            optimizer
        ) or meta.get("optimizer_variables") != len(variables):
            raise ValueError("Survival checkpoint optimizer does not match")
        values = [archive[f"optimizer.{i}"] for i in range(len(variables))]
        if any(
            value.shape != tuple(var.shape)
            or value.dtype != var.dtype.as_numpy_dtype
            or not np.isfinite(value).all()
            for var, value in zip(variables, values)
        ):
            raise ValueError("Invalid survival checkpoint optimizer weights")
    for name in dict.fromkeys(key.split(".")[0] for key in loaded.weights):
        layer = model.get_layer(name)
        layer.set_weights(
            [loaded.weights[f"{name}.{i}"] for i in range(len(layer.weights))]
        )
    for variable, value in zip(variables, values):
        variable.assign(value)
    return loaded.manifest


def _visible_board(board):
    known = board[..., 1:2] > 0.5
    return np.concatenate((np.where(known, board[..., 0:1], 0.0), known), axis=-1)


def _split_heads(tokens):
    batch, count = tokens.shape[:2]
    return tokens.reshape(batch, count, HEADS, HEAD_WIDTH).transpose(0, 2, 1, 3)


def _numpy_history(history, mask, weights):
    kernel = weights["history_token.0"]
    recurrent = weights["history_token.1"]
    bias = weights["history_token.2"]
    projected = (history * SCALAR_SCALE) @ kernel + bias
    state = np.zeros((len(history), WIDTH), dtype=np.float32)
    for step in range(HISTORY_LENGTH):
        updated = np.tanh(projected[:, step] + state @ recurrent)
        state = np.where(mask[:, step, None], updated, state)
    return state


def predict_numpy(model, inputs):
    """Score a batch using the exported weights and NumPy operations."""
    weights = model.weights

    def dense(name, x):
        return x @ weights[f"{name}.0"] + weights[f"{name}.1"]

    board = _visible_board(inputs["board"])
    pieces = inputs["pieces"]
    batch = len(board)
    rows = dense("row_token", board.reshape(batch, ROWS, COLS * 2))
    rows += weights["row_position.0"]
    ordered_pieces = weights["piece_embedding.0"][pieces + 1]
    ordered_pieces += weights["piece_position.0"]
    state = dense("state_token", inputs["state"] * SCALAR_SCALE)
    history = _numpy_history(inputs["history"], inputs["history_mask"], weights)
    context = np.concatenate(
        (rows, ordered_pieces, state[:, None, :], history[:, None, :]), axis=1
    )
    context_mask = np.concatenate(
        (
            np.any(board[..., 1] > 0.5, axis=-1),
            pieces >= 0,
            np.ones((batch, 1), dtype=bool),
            np.any(inputs["history_mask"], axis=-1, keepdims=True),
        ),
        axis=1,
    )
    afterboards = _visible_board(inputs["afterboards"])
    count = afterboards.shape[1]
    afterpieces = weights["piece_embedding.0"][inputs["afterpieces"] + 1]
    encoded = np.concatenate(
        (
            afterboards.reshape(batch, count, ROWS * COLS * 2),
            afterpieces.reshape(batch, count, PIECES * WIDTH),
            inputs["candidates"] * SCALAR_SCALE,
        ),
        axis=-1,
    )
    candidates = np.tanh(dense("afterstate", encoded))
    q = _split_heads(dense("query", candidates))
    k = _split_heads(dense("key", context))
    v = _split_heads(dense("value", context))
    attention = (q @ k.swapaxes(-1, -2)) / np.sqrt(HEAD_WIDTH)
    attention = np.where(context_mask[:, None, None, :], attention, -1e9)
    softmax = np.exp(attention - attention.max(axis=-1, keepdims=True))
    softmax /= softmax.sum(axis=-1, keepdims=True)
    attended = (softmax @ v).transpose(0, 2, 1, 3).reshape(batch, count, WIDTH)
    mixed = np.tanh(dense("mix", np.concatenate((candidates, attended), axis=-1)))
    valid = inputs["mask"]
    hazards = np.where(valid[..., None], dense("hazard", mixed), 0.0)
    activation = np.where(valid, dense("activation", mixed)[..., 0], 0.0)
    productive = np.logaddexp(0.0, dense("productive", mixed)[..., 0])
    survival_logs = -np.logaddexp(0.0, hazards).sum(axis=-1)
    outputs = {
        "hazard_logits": hazards,
        "activation_logits": activation,
        "risk": np.where(valid, -np.expm1(survival_logs), 0.0),
        "activation": np.where(valid, np.exp(-np.logaddexp(0.0, -activation)), 0.0),
        "productive": np.where(valid, productive, 0.0),
    }
    if model.manifest.ranking:
        outputs["ranking_logits"] = np.where(
            valid, dense("ranking", mixed)[..., 0], 0.0
        )
    return outputs
