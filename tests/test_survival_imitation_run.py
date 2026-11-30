import json
import sys

import numpy as np
import pytest

from qtris.cli.survival_first import main
from qtris.survival.experiment import read_bundle


def test_imitation_cli_saves_relabelled_games_and_checks_collector(
    tmp_path, monkeypatch, capsys
):
    bundle = tmp_path / "player"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "survival-first",
            "imitate",
            "--output",
            str(bundle),
            "--seed",
            "56",
            "--episodes",
            "1",
            "--steps",
            "2",
            "--epochs",
            "1",
            "--batch-size",
            "2",
        ],
    )
    main()
    run = json.loads(capsys.readouterr().out)
    assert run["optimizer_steps"] == 3
    assert run["training_seeds"] == [56, 57]
    assert run["weights"] == read_bundle(bundle)["weights"]
    for seed in run["training_seeds"]:
        with np.load(
            bundle / "examples" / f"seed{seed}.npz", allow_pickle=False
        ) as roots:
            assert len(roots["teacher_keys"]) == 2
            assert list(roots["lock"]) == [0, 1]
            widths = np.diff(roots["candidate_offsets"])
            assert sum(widths) == len(roots["afterboards"])
            assert (roots["imitation_target"] < widths).all()
    (bundle / "collector.npz").write_bytes((bundle / "player.npz").read_bytes())
    with pytest.raises(ValueError, match="collector and training lineage"):
        read_bundle(bundle)
