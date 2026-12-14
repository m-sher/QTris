import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from TetrisEnv.CSurvivalRollout import CSurvivalRollout

from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.geometry_residual import (
    FEATURES,
    FORMAT,
    GeometryResidual,
    board_height,
    checkpoint_hashes,
    geometry_features,
    position_geometry,
)
from qtris.survival.legacy_attention import LegacyAttentionController
from qtris.survival.model import CandidateForecast


def test_geometry_residual_checks_parent_and_payload(tmp_path):
    prefix = tmp_path / "ckpt-1"
    for ending in (".index", ".data-00000-of-00001", ".objective.json"):
        prefix.with_suffix(ending).write_bytes(ending.encode())
    source = "checkpoints/example"
    payload = tmp_path / "geometry.npz"
    np.savez(
        payload,
        features=FEATURES,
        center=np.zeros(len(FEATURES)),
        scale=np.ones(len(FEATURES)),
        weights=np.arange(len(FEATURES), dtype=np.float64),
        metadata=json.dumps(
            dict(active_only=True, config=dict(active_only=True, checkpoint=source))
        ),
    )
    manifest = {
        "format": FORMAT,
        "source_checkpoint": source,
        "checkpoint_sha256": checkpoint_hashes(prefix),
        "payload_sha256": sha256(payload.read_bytes()).hexdigest(),
    }
    (tmp_path / "geometry.json").write_text(json.dumps(manifest))

    residual = GeometryResidual.load(tmp_path, prefix)
    np.testing.assert_array_equal(residual.weights, np.arange(len(FEATURES)))
    assert not residual.weights.flags.writeable
    prefix.with_suffix(".index").write_bytes(b"another checkpoint")
    with pytest.raises(ValueError, match="different checkpoint"):
        GeometryResidual.load(tmp_path, prefix)
    payload.write_bytes(b"changed payload")
    with pytest.raises(ValueError, match="payload hash mismatch"):
        GeometryResidual.load(tmp_path, prefix)


def test_exact_controller_geometry_matches_native_training_order():
    residual = GeometryResidual(
        np.zeros(len(FEATURES)),
        np.ones(len(FEATURES)),
        np.linspace(-1, 1, len(FEATURES)),
    )
    controller = LegacyAttentionController(geometry_residual=residual)
    game = MatchedEnv(0, PressureLaw(), 70)
    observation = game.public()
    for _ in range(70):
        position = controller.collect(observation)
        if position.observation.b2b >= 0:
            break
        chosen, _ = controller.select_fallback(position)
        controller.commit(position, chosen)
        played = game.play(chosen.keys)
        assert not played.died
        observation = played.observation
    assert position.coverage_complete and position.observation.b2b >= 0

    root = position.observation
    batch = CSurvivalRollout().enumerate(
        [position.features.board], [root.pieces], [root.b2b], [root.combo]
    )
    np.testing.assert_array_equal(
        batch.moves,
        [
            (candidate.is_hold, *candidate.placement)
            for candidate in position.candidates
        ],
    )
    post_bank, _, clears, attack, died = batch.effects.T
    expected_features = geometry_features(
        board_height(position.features.board),
        (batch.boards[..., None] >> np.arange(10)) & 1,
        batch.board_cost,
        root.b2b,
        root.combo,
        post_bank,
        clears,
        attack,
        batch.next_pieces,
    )
    np.testing.assert_array_equal(position_geometry(position), expected_features)

    logits = np.linspace(-1, 1, len(batch.moves), dtype=np.float32)
    expected = logits + np.clip(expected_features, -5, 5) @ residual.weights
    np.testing.assert_array_equal(residual.adjust(position, logits), expected)
    live = np.flatnonzero((died == 0) & (post_bank >= root.b2b))
    empty = np.zeros(len(batch.moves))
    choice, reason = controller._select(
        position, CandidateForecast(empty, empty, empty, logits)
    )
    assert reason == "keep"
    assert choice is position.candidates[live[expected[live].argmax()]]

    inactive = replace(position, observation=replace(root, b2b=-1))
    pending = replace(position, observation=replace(root, pending=1))
    incomplete = replace(position, coverage_complete=False)
    unknown = replace(
        position, features=replace(position.features, known=np.zeros((40, 10), bool))
    )
    for other in inactive, pending, incomplete, unknown:
        assert residual.adjust(other, logits) is logits
