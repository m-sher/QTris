import subprocess
from pathlib import Path

import numpy as np
import pytest
from TetrisEnv.CB2BSearch import CB2BSearch

from qtris.data.placement_features import (
    build_placement_target,
    require_oracle_contract,
    write_oracle_contract,
)
from qtris.pretraining.placement import Pretrainer


def test_frontier_scores_do_not_retain_shallow_peaks(tmp_path):
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "oracle_invariants"
    subprocess.run(
        [
            "cc",
            "-O1",
            "-std=c99",
            "-fopenmp",
            str(root / "tests/oracle_score_invariants.c"),
            str(root / "tetrisenv/TetrisEnv/pathfinder.c"),
            "-lm",
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)


@pytest.mark.parametrize("depth", [1, 4])
def test_exported_teacher_choice_has_maximum_policy_label(depth):
    oracle = CB2BSearch()
    board = np.zeros((40, 10), np.float32)
    board[39, [0, 1, 2, 3, 6, 7, 8, 9]] = 1
    board[38, [0, 1, 2, 7, 8, 9]] = 1
    queue = np.array([6, 2, 7, 5, 4, 1, 3], np.int32)
    best, sequence, actions, scores, sequences, rows = oracle.search_with_scores(
        board, 6, 1, queue, 12, -1, 0, search_depth=depth, beam_width=16
    )
    matching = np.flatnonzero((actions == best) & (sequences == sequence).all(axis=1))
    assert len(matching) == 1
    chosen = int(matching[0])
    assert scores[chosen] == scores.max()
    assert np.isfinite(scores).all() and (scores > -1e29).all()
    features, packed = build_placement_target(actions, scores, rows, 6, 1, 6, 39)
    assert packed.max() == scores[chosen]
    legal = packed > -1e29
    assert np.all(features[legal, :7].sum(axis=1) == 1)
    best_without_labels, sequence_without_labels = oracle.search(
        board, 6, 1, queue, 12, -1, 0, search_depth=depth, beam_width=16
    )
    assert best_without_labels == best
    np.testing.assert_array_equal(sequence_without_labels, sequence)


def test_dataset_contract_roundtrip_and_rejection(tmp_path):
    with pytest.raises(ValueError, match="Regenerate or relabel"):
        require_oracle_contract(tmp_path)
    write_oracle_contract(tmp_path)
    require_oracle_contract(tmp_path)
    (tmp_path / "oracle_scores.json").write_text('{"score_contract":"mixed_depth"}')
    with pytest.raises(ValueError, match="incompatible"):
        require_oracle_contract(tmp_path)


def test_pretraining_rejects_unversioned_training_and_validation_data(tmp_path):
    trainer = Pretrainer(dataset_path=str(tmp_path))
    with pytest.raises(ValueError, match="incompatible"):
        trainer._load_dataset(1)
    with pytest.raises(ValueError, match="incompatible"):
        trainer._load_eval(str(tmp_path), 1)


def test_dagger_rejects_unversioned_destination_without_modifying_it(tmp_path):
    from qtris.data.dagger import _load_existing

    marker = tmp_path / "existing_data"
    marker.write_text("preserve")
    with pytest.raises(ValueError, match="incompatible"):
        _load_existing(str(tmp_path))
    assert marker.read_text() == "preserve"


def test_collection_rejects_unversioned_destination_before_rollout(tmp_path):
    from types import SimpleNamespace

    from qtris.data.gen_placement import main

    marker = tmp_path / "existing_data"
    marker.write_text("preserve")
    with pytest.raises(ValueError, match="incompatible"):
        main(SimpleNamespace(output=str(tmp_path), num_steps=0))
    assert marker.read_text() == "preserve"
