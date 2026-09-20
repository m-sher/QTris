import sys

import pytest

from qtris.cli.train import main
from qtris.config import PRETRAINED_CHECKPOINT_DIR, TRAINING_CHECKPOINT_DIR


@pytest.fixture
def dispatch(monkeypatch):
    captured = []
    monkeypatch.setattr("qtris.training._1v1_placement_az.main", captured.append)
    monkeypatch.setattr("qtris.training.placement_az.main", captured.append)
    monkeypatch.setattr(
        "tf_agents.system.multiprocessing.handle_main", lambda fn, argv: fn(argv)
    )
    return captured


@pytest.mark.parametrize("gamma", ["0.95", "0.99", "1.0"])
def test_1v1_accepts_gamma(monkeypatch, dispatch, gamma):
    monkeypatch.setattr(sys, "argv", ["train", "--mode", "1v1", "--gamma", gamma])
    main()
    assert dispatch[0].gamma == float(gamma)


def test_1v1_defaults_and_initialization(monkeypatch, dispatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--mode", "1v1", "--init-checkpoint", PRETRAINED_CHECKPOINT_DIR],
    )
    main()
    args = dispatch[0]
    assert args.gamma is None
    assert args.risk_threshold == 0.1
    assert args.init_checkpoint == PRETRAINED_CHECKPOINT_DIR
    assert args.checkpoint_dir == TRAINING_CHECKPOINT_DIR
    assert args.num_simulations == 256 and args.leaves_per_round == 8
    assert args.horizon == 64 and args.batch_size == 512 and args.num_epochs == 4


def test_solo_training_requires_explicit_destination(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--mode", "single"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_train_defaults_to_1v1(monkeypatch, dispatch):
    monkeypatch.setattr(sys, "argv", ["train"])
    main()
    assert dispatch[0].mode == "1v1"
    assert dispatch[0].checkpoint_dir == TRAINING_CHECKPOINT_DIR
