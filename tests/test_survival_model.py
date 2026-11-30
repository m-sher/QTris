import os
import signal
from time import perf_counter, sleep

import numpy as np
import pytest
import tensorflow as tf

from qtris.survival.model import (
    CANDIDATE_CAPACITY,
    HORIZON,
    HISTORY_LENGTH,
    PositionFeatures,
    Provenance,
    build_model,
    export_numpy,
    load_numpy,
    masked_losses,
    pack_inputs,
    predict_numpy,
    read_manifest,
    restore_checkpoint,
    save_checkpoint,
    train_step,
)
from qtris.survival.worker import InferenceWorker

PROVENANCE = Provenance("policy-0", "pressure-law-0")


def _inputs():
    rng = np.random.default_rng(2)
    known = np.ones((40, 10), dtype=bool)
    known[:-24] = False
    pieces = np.array([3, 0, 5, 6, 7, 2, 1])
    afterpieces = np.array([5, 3, 6, 7, 2, 1, -1])
    root = PositionFeatures(rng.integers(0, 2, (40, 10)), known, pieces, np.zeros(12))
    candidates = [
        PositionFeatures(rng.integers(0, 2, (40, 10)), known, afterpieces, np.zeros(12))
        for _ in range(3)
    ]
    history = rng.uniform(-1, 8, (HISTORY_LENGTH + 3, 12)).astype(np.float32)
    inputs = pack_inputs(root, history, candidates)
    np.testing.assert_array_equal(inputs["history"][0], history[-HISTORY_LENGTH:])
    assert not np.any(inputs["board"][0, :-24])
    assert inputs["afterpieces"][0, 0, -1] == -1
    return {
        key: value[:, :4]
        if key in ("afterboards", "afterpieces", "candidates", "mask")
        else value
        for key, value in inputs.items()
    }


def _labels():
    hazards = np.zeros((1, 4, HORIZON), np.float32)
    hazards[0, 0, 1] = 1
    mask = np.zeros_like(hazards, dtype=bool)
    mask[0, 0, :2] = True
    return {
        "hazard_target": hazards,
        "hazard_mask": mask,
        "activation_target": np.array([[1, 0, 0, 0]], np.float32),
        "activation_mask": np.array([[1, 1, 0, 0]], bool),
        "productive_target": np.array([[3, 4, 0, 0]], np.float32),
        "productive_mask": np.array([[1, 1, 0, 0]], bool),
        "pair_indices": np.array([[[1, 0], [0, -1], [3, 1]]], np.int32),
        "pair_mask": np.array([[1, 0, 1]], bool),
        "immediate_productive": np.array([[2, 1, np.nan, np.nan]], np.float32),
    }


def test_export_matches_trainable_forecasts_and_masks_unknown_cells(tmp_path):
    model = build_model()
    optimizer = tf.keras.optimizers.Adam(3e-4)
    inputs = _inputs()
    initial = model(inputs)
    np.testing.assert_allclose(initial["risk"][0, :3], 0.05, atol=1e-6)
    stats = train_step(model, optimizer, inputs, _labels())
    assert np.isfinite([float(v) for v in stats.values()]).all()
    assert int(optimizer.iterations.numpy()) == 1
    assert np.any(model.hazard.kernel.numpy())
    path = tmp_path / "weights.npz"
    export = export_numpy(path, model, PROVENANCE)
    loaded = load_numpy(path, PROVENANCE)
    assert export == read_manifest(path) == loaded.manifest
    assert len(export.fingerprint) == 64
    hidden = dict(inputs, board=inputs["board"].copy())
    hidden["board"][:, :-24, :, 0] = 1
    expected = model(inputs)
    actual = predict_numpy(loaded, hidden)
    for name, values in expected.items():
        np.testing.assert_allclose(
            predict_numpy(loaded, inputs)[name], values, atol=2e-6
        )
        np.testing.assert_allclose(actual[name], values, atol=2e-6)
        np.testing.assert_allclose(model(hidden)[name], values, atol=2e-6)
        assert np.count_nonzero(actual[name][0, 3]) == 0


def test_masked_labels_and_pairs_cannot_change_loss():
    inputs = _inputs()
    outputs = build_model()(inputs)
    labels = _labels()
    expected = masked_losses(outputs, labels, inputs["mask"])
    changed = {
        **labels,
        "hazard_target": labels["hazard_target"].copy(),
        "activation_target": labels["activation_target"].copy(),
        "productive_target": labels["productive_target"].copy(),
        "pair_indices": labels["pair_indices"].copy(),
    }
    changed["hazard_target"][~labels["hazard_mask"]] = np.nan
    changed["activation_target"][0, 2:] = np.nan
    changed["productive_target"][0, 2:] = np.nan
    changed["pair_indices"][0, 1] = [0, 1000]
    changed["hazard_mask"] = labels["hazard_mask"].copy()
    changed["hazard_mask"][0, 3] = True
    changed["productive_mask"] = labels["productive_mask"].copy()
    changed["productive_mask"][0, 3] = True
    np.testing.assert_allclose(
        list(masked_losses(outputs, changed, inputs["mask"]).values()),
        list(expected.values()),
    )
    assert float(expected["pair"]) > 0
    assert (
        float(masked_losses(outputs, labels, np.zeros_like(inputs["mask"]))["loss"])
        == 0
    )


def test_checkpoint_restores_optimizer_and_validates_provenance(tmp_path):
    model = build_model()
    optimizer = tf.keras.optimizers.Adam(3e-4)
    inputs = _inputs()
    train_step(model, optimizer, inputs, _labels())
    checkpoint = tmp_path / "checkpoint.npz"
    manifest = save_checkpoint(checkpoint, model, optimizer, PROVENANCE)
    export = export_numpy(tmp_path / "export.npz", model, PROVENANCE)
    assert read_manifest(checkpoint) == manifest == export
    new_model = build_model()
    new_optimizer = tf.keras.optimizers.Adam(3e-4)
    with pytest.raises(ValueError, match="provenance"):
        restore_checkpoint(
            checkpoint, new_model, new_optimizer, Provenance("other", "pressure-law-0")
        )
    assert (
        restore_checkpoint(checkpoint, new_model, new_optimizer, PROVENANCE) == manifest
    )
    for initial, restored in zip(model.weights, new_model.weights, strict=True):
        np.testing.assert_array_equal(initial.numpy(), restored.numpy())
    for initial, restored in zip(
        optimizer.variables(), new_optimizer.variables(), strict=True
    ):
        np.testing.assert_array_equal(initial.numpy(), restored.numpy())
    train_step(model, optimizer, inputs, _labels())
    train_step(new_model, new_optimizer, inputs, _labels())
    for initial, restored in zip(model.weights, new_model.weights, strict=True):
        np.testing.assert_array_equal(initial.numpy(), restored.numpy())


@pytest.mark.parametrize("ranking", [False, True])
def test_worker_obeys_deadline_and_never_returns_an_old_request(
    tmp_path, monkeypatch, ranking
):
    export = tmp_path / "weights.npz"
    export_numpy(export, build_model(ranking=ranking), PROVENANCE)
    (tmp_path / "tensorflow.py").write_text(
        "raise RuntimeError('worker imported TF')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    inputs = _inputs()
    expected = predict_numpy(load_numpy(export), inputs)
    with InferenceWorker(export) as worker:
        assert worker.ranking == ranking
        pid = worker._process.pid
        os.kill(pid, signal.SIGSTOP)
        try:
            start = perf_counter()
            assert worker.predict(inputs, start + 0.02) is None
            assert perf_counter() - start < 0.5
            first = worker._request_id
        finally:
            os.kill(pid, signal.SIGCONT)
        deadline = perf_counter() + 5
        second = worker.submit(inputs)
        while second is None and perf_counter() < deadline:
            sleep(0.001)
            second = worker.submit(inputs)
        assert first < second
        assert worker.poll(first) is None
        result = worker.poll(second)
        while result is None and perf_counter() < deadline:
            sleep(0.001)
            result = worker.poll(second)
        assert result is not None
        np.testing.assert_allclose(
            result.death_risk, expected["risk"][0, :3], atol=2e-6
        )
        np.testing.assert_allclose(
            result.activation, expected["activation"][0, :3], atol=2e-6
        )
        np.testing.assert_allclose(
            result.residual_attack, expected["productive"][0, :3], atol=2e-6
        )
        if ranking:
            np.testing.assert_allclose(
                result.ranking_logits, expected["ranking_logits"][0, :3], atol=2e-6
            )
        else:
            assert result.ranking_logits is None


def test_ranking_artifact_restores_and_matches_wide_offline_prediction(tmp_path):
    model = build_model(ranking=True)
    optimizer = tf.keras.optimizers.Adam()
    checkpoint, export = tmp_path / "checkpoint.npz", tmp_path / "weights.npz"
    manifest = save_checkpoint(checkpoint, model, optimizer, PROVENANCE)
    assert manifest.ranking
    assert export_numpy(export, model, PROVENANCE) == manifest
    count = CANDIDATE_CAPACITY + 1
    features = PositionFeatures(
        np.zeros((40, 10), dtype=bool),
        np.ones((40, 10), dtype=bool),
        np.arange(1, 8),
        np.zeros(12),
    )
    inputs = pack_inputs(features, (), [features] * count, capacity=count + 1)
    assert int(inputs["mask"].sum()) == count
    logits = model(inputs)["ranking_logits"]
    assert float(logits[0, -1]) == 0
    np.testing.assert_allclose(
        predict_numpy(load_numpy(export), inputs)["ranking_logits"], logits, atol=2e-6
    )
    with pytest.raises(ValueError, match="ranking mode"):
        restore_checkpoint(checkpoint, build_model(), optimizer, PROVENANCE)
    restored = build_model(ranking=True)
    assert (
        restore_checkpoint(checkpoint, restored, tf.keras.optimizers.Adam(), PROVENANCE)
        == manifest
    )
    np.testing.assert_array_equal(restored(inputs)["ranking_logits"], logits)


def test_bundle_requires_matching_provenance_and_audited_pressure(tmp_path):
    from qtris.survival.experiment import (
        GATE,
        OBSERVATION,
        RULES,
        policy_groups,
        read_bundle,
        save_json,
    )
    from qtris.survival.game import PressureLaw

    trace = tmp_path / "heldout.npy"
    np.save(trace, [1, 2, 3])
    law = PressureLaw(traces=(trace,))
    model = build_model()
    provenance = Provenance("policy-0", law.name)
    exported = export_numpy(tmp_path / "player.npz", model, provenance)
    optimizer = tf.keras.optimizers.Adam()
    save_checkpoint(tmp_path / "training.npz", model, optimizer, provenance)
    data = {
        "rules": RULES,
        "observation": OBSERVATION,
        "gate": GATE,
        "weights": exported.fingerprint,
        "continuation": provenance.continuation_policy,
        "law": provenance.pressure_law,
    }
    save_json(tmp_path / "run.json", data)
    save_json(
        tmp_path / "qualification.json",
        {
            **data,
            "reference_id": law.reference_id,
            "lock_limit": 100,
            "groups": {"pending": {"qualified": True}},
        },
    )
    assert policy_groups(tmp_path, read_bundle(tmp_path), law) == ["pending"]
    assert policy_groups(tmp_path, data) == []
    assert policy_groups(tmp_path, data, PressureLaw(0.2)) == []
    np.save(trace, [1, 2, 4])
    assert policy_groups(tmp_path, data, law) == []
    assert PressureLaw(0.150000001).name != PressureLaw(0.150000002).name
    save_checkpoint(
        tmp_path / "training.npz", model, optimizer, Provenance("other", law.name)
    )
    with pytest.raises(ValueError, match="metadata"):
        read_bundle(tmp_path)
