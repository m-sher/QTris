"""Score exact-gated placements with the pretrained placement attention policy."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from qtris.data.placement_features import (
    MCTS_CANDIDATE_CAPACITY,
    MODEL_ROWS,
    PLACEMENT_FEATURE_DIM,
    encode_placement_features,
)

from .controller import Controller, Position, _action_order
from .geometry_residual import GeometryResidual
from .model import COLS, PIECES, ROWS, CandidateForecast

_POLICY_INPUTS = (
    ((1, MODEL_ROWS, COLS, 1), np.float32),
    ((1, PIECES), np.int64),
    ((1, 3), np.float32),
    ((1, MCTS_CANDIDATE_CAPACITY, PLACEMENT_FEATURE_DIM), np.float32),
    ((1, MCTS_CANDIDATE_CAPACITY), np.bool_),
)


def attention_inputs(position: Position):
    """Encode a complete public position using the placement-model input contract."""
    if len(position.candidates) > MCTS_CANDIDATE_CAPACITY:
        raise ValueError("attention policy requires at most 128 candidates")
    observation = position.observation
    inputs = tuple(np.zeros(shape, dtype) for shape, dtype in _POLICY_INPUTS)
    board, pieces, stats, placements, mask = inputs
    board[0, :, :, 0] = observation.board
    pieces[0] = observation.pieces
    stats[0] = observation.b2b, observation.combo, observation.pending
    active, hold, preview = observation.pieces[:3]
    for i, candidate in enumerate(position.candidates):
        piece = (hold or preview) if candidate.is_hold else active
        placements[0, i] = encode_placement_features(
            piece, *candidate.placement, candidate.is_hold, ROWS - 1
        )
        mask[0, i] = True
    for array in inputs:
        array.setflags(write=False)
    return inputs


def attention_logits(network, inputs):
    """Return raw policy logits from one CPU attention pass."""
    import tensorflow as tf

    with tf.device("/CPU:0"):
        return network.policy_value(tuple(map(tf.convert_to_tensor, inputs)))[
            0
        ].numpy()[0]


class LegacyAttentionController(Controller):
    def __init__(
        self, predictor=None, profile=None, *, geometry_residual=None, **kwargs
    ):
        super().__init__(predictor, profile, **kwargs)
        self.geometry_residual = geometry_residual

    def inference_admission(self, position, reason):
        if reason not in {"inactive", "keep"} or not position.coverage_complete:
            return False, reason
        if len(position.candidates) > MCTS_CANDIDATE_CAPACITY:
            return False, "candidate_capacity_fallback"
        return self.predictor is not None, reason

    def inference_inputs(self, position):
        return attention_inputs(position)

    def _ranking_order(self, candidate, score, _active):
        return candidate.possibly_dies, -score, _action_order(candidate)

    def _select(self, position, forecast):
        if (
            self.geometry_residual is not None
            and forecast is not None
            and forecast.ranking_logits is not None
        ):
            logits = self.geometry_residual.adjust(position, forecast.ranking_logits)
            forecast = replace(forecast, ranking_logits=logits)
        return super()._select(position, forecast)


class AttentionWorker:
    """Run at most one attention request and wait only until its decision deadline."""

    def __init__(self, networks):
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="attention"
        )
        self._lock = Lock()
        self._request = None
        try:
            warmup = tuple(np.ones(shape, dtype) for shape, dtype in _POLICY_INPUTS)
            for network in networks:
                self._executor.submit(attention_logits, network, warmup).result()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._executor.shutdown(cancel_futures=True)

    def predict(self, network, inputs, deadline):
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if perf_counter() >= deadline or (
                self._request is not None and not self._request.done()
            ):
                return None
            request = self._executor.submit(attention_logits, network, inputs)
            self._request = request
        finally:
            self._lock.release()
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return None
        try:
            logits = request.result(timeout=remaining)
        except TimeoutError:
            return None
        if perf_counter() >= deadline:
            return None
        scores = logits[inputs[-1][0]]
        if not np.isfinite(scores).all():
            return None
        zero = np.zeros_like(scores)
        return CandidateForecast(zero, zero, zero, ranking_logits=scores)


@dataclass(frozen=True)
class AttentionPredictor:
    worker: AttentionWorker
    network: object

    def predict(self, inputs, deadline):
        return self.worker.predict(self.network, inputs, deadline)


def open_legacy_controllers(stack, *paths, geometry_residuals=None):
    """Load and warm CPU placement checkpoints and share a worker across their games."""
    import tensorflow as tf

    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import resolve_checkpoint

    checkpoints = tuple(resolve_checkpoint(Path(path).resolve()) for path in paths)
    bundles = (
        (None,) * len(checkpoints) if geometry_residuals is None else geometry_residuals
    )
    residuals = tuple(
        GeometryResidual.load(bundle, checkpoint) if bundle is not None else None
        for bundle, checkpoint in zip(bundles, checkpoints, strict=True)
    )
    with tf.device("/CPU:0"):
        networks = {
            checkpoint: load_placement_checkpoint(checkpoint, sims=0)[0]
            for checkpoint in dict.fromkeys(checkpoints)
        }
    worker = stack.enter_context(AttentionWorker(networks.values()))
    return tuple(
        LegacyAttentionController(
            AttentionPredictor(worker, networks[checkpoint]),
            geometry_residual=residual,
        )
        for checkpoint, residual in zip(checkpoints, residuals, strict=True)
    ), checkpoints
