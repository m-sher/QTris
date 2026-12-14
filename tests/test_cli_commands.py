import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtris.cli import datagen, demo, pretrain, survival_first, train
from qtris.config import TRAINING_CHECKPOINT_DIR, PretrainConfig

_RUNNERS = (
    "qtris.training._1v1_placement_az",
    "qtris.training.placement_az",
    "qtris.demo.placement",
    "qtris.demo.placement_1v1",
    "qtris.demo.survival_first",
    "qtris.demo.replays",
    "qtris.data.gen_placement",
    "qtris.data.dagger",
    "qtris.pretraining.placement",
    "qtris.survival.experiment",
    "qtris.survival.imitation_run",
    "qtris.survival.live_pc10",
    "qtris.survival.live_wildcard197",
)


@pytest.fixture
def runners(monkeypatch):
    for module in _RUNNERS:
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(
        sys.modules,
        "tf_agents",
        SimpleNamespace(
            system=SimpleNamespace(
                multiprocessing=SimpleNamespace(handle_main=lambda run, argv: run(argv))
            )
        ),
    )
    monkeypatch.setattr(os, "environ", os.environ.copy())

    def install(module, **callbacks):
        calls = []
        if not callbacks:
            callbacks = {"main": calls.append}
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**callbacks))
        return calls

    return install


@pytest.mark.parametrize(
    "command,argv,visible,hidden",
    [
        (train, [], "--q-norm", "--trace-harvest-cap"),
        (train, ["--mode=single"], "--trace-harvest-cap", "--q-norm"),
        (demo, [], "--four-wide", "--opponent"),
        (demo, ["--mode=1v1"], "--opponent", "--four-wide"),
        (demo, ["--controller=public-mcts"], "--pc10-planner", "--c-puct"),
        (demo, ["--replays"], "--replays", "--checkpoint"),
        (datagen, [], "--num-steps", "--checkpoint"),
        (datagen, ["--dagger"], "--checkpoint", "--save-every"),
        (datagen, ["--label-states=states"], "--save-every", "--num-steps"),
    ],
)
def test_help_shows_selected_options(command, argv, visible, hidden, capsys, runners):
    with pytest.raises(SystemExit) as error:
        command.main([*argv, "--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert visible in output and hidden not in output


def test_train_preserves_launcher_options(runners):
    calls = runners("qtris.training._1v1_placement_az")
    train.main(
        [
            "--mode",
            "1v1",
            "--checkpoint-dir",
            TRAINING_CHECKPOINT_DIR,
            "--num-games",
            "16",
            "--horizon",
            "64",
            "--num-simulations",
            "256",
            "--leaves-per-round",
            "8",
            "--batch-size",
            "512",
            "--max-game-steps",
            "512",
            "--eval-interval",
            "20",
            "--n-step",
            "14",
            "--q-norm",
            "--num-epochs",
            "4",
            "--wandb",
        ]
    )
    (args,) = calls
    assert args.mode == "1v1" and args.wandb and args.q_norm
    assert args.gamma is None and args.checkpoint_dir == TRAINING_CHECKPOINT_DIR
    assert (
        args.pool_interval,
        args.max_pool_size,
        args.eval_games,
        args.risk_threshold,
    ) == (10, 30, 32, 0.10)
    assert not hasattr(args, "garbage_traces")


@pytest.mark.parametrize(
    "extra,expected_cap",
    [
        ([], 256),
        (["--garbage-traces", "traces", "--trace-harvest-cap", "0"], 0),
        (
            [
                "--garbage-traces",
                "traces",
                "--curriculum",
                "--curriculum-start",
                "0",
                "--trace-tiers",
                "easy,hard",
            ],
            256,
        ),
    ],
)
def test_train_preserves_solo_defaults(runners, extra, expected_cap):
    calls = runners("qtris.training.placement_az")
    train.main(["--mode=single", "--checkpoint-dir=out", *extra])
    (args,) = calls
    assert (args.num_games, args.horizon, args.batch_size, args.num_epochs) == (
        16,
        64,
        512,
        4,
    )
    assert (args.num_simulations, args.leaves_per_round, args.gamma) == (256, 8, None)
    assert (args.learning_rate, args.replay_capacity, args.gae_lambda) == (
        3e-4,
        8000,
        1,
    )
    assert (args.garbage_chance_min, args.garbage_chance_max) == (0, 0.2)
    assert (args.garbage_rows_min, args.garbage_rows_max) == (1, 4)
    assert args.trace_free_envs == 2 and args.trace_harvest_cap == expected_cap
    assert not hasattr(args, "q_norm")


@pytest.mark.parametrize(
    "command,argv",
    [
        (train, ["--garbage-chance-max=0.2"]),
        (train, ["--mode=single", "--checkpoint-dir=out", "--eval-games=32"]),
        (train, ["--mode=single", "--checkpoint-dir=out", "--trace-harvest-cap=256"]),
        (train, ["--mode=single", "--checkpoint-dir=out", "--curriculum"]),
        (train, ["--mode=single", "--checkpoint-dir=out", "--curriculum-start=0"]),
        (
            train,
            [
                "--mode=single",
                "--checkpoint-dir=out",
                "--garbage-traces=traces",
                "--curriculum-start=0",
            ],
        ),
        (
            train,
            [
                "--mode=single",
                "--checkpoint-dir=out",
                "--garbage-traces=traces",
                "--curriculum",
                "--num-games=2",
            ],
        ),
        (
            train,
            [
                "--mode=single",
                "--checkpoint-dir=out",
                "--garbage-traces=traces",
                "--garbage-rows-max=4",
            ],
        ),
        (
            train,
            [
                "--mode=single",
                "--checkpoint-dir=out",
                "--garbage-traces=traces",
                "--no-harvest",
                "--trace-harvest-cap=256",
            ],
        ),
        (train, ["--mode=single", "--checkpoint-dir=out", "--garbage-rows-min=5"]),
        (train, ["--eval-interval=0"]),
        (train, ["--leaves-per-round=17"]),
        (train, ["--gamma=nan"]),
        (train, ["--learning-rate=inf"]),
        (demo, ["--replays", "--mode=single"]),
        (demo, ["--replays", "--seed=0"]),
        (demo, ["--opponent=other"]),
        (demo, ["--mode=1v1", "--opponent=other", "--garbage-chance=0.15"]),
        (demo, ["--mode=1v1", "--opponent=other", "--num-simulations=0"]),
        (demo, ["--num-simulations=0", "--leaves-per-round=8"]),
        (demo, ["--controller=survival-first", "--num-simulations=0"]),
        (demo, ["--controller=public-mcts", "--mode=1v1", "--checkpoint=model"]),
        (demo, ["--controller=public-mcts", "--trace-tier=hard", "--checkpoint=model"]),
        (demo, ["--c-puct=1.5"]),
        (demo, ["--trace-tier=hard"]),
        (demo, ["--garbage-traces=traces", "--garbage-chance=0.15"]),
        (demo, ["--garbage-chance=nan"]),
        (
            demo,
            ["--controller=public-mcts", "--checkpoint=model", "--search-budget-ms=0"],
        ),
        (datagen, ["--checkpoint=model"]),
        (datagen, ["--dagger"]),
        (datagen, ["--dagger", "--checkpoint=model", "--save-every=1"]),
        (datagen, ["--dagger", "--label-states=states"]),
        (datagen, ["--label-states=states", "--seed=0"]),
        (datagen, ["--label-states=states", "--num-steps=200000"]),
        (datagen, ["--label-states=states", "--save-every=0"]),
        (datagen, ["--num-steps=0"]),
    ],
)
def test_rejects_inapplicable_or_invalid_options_before_import(command, argv, runners):
    with pytest.raises(SystemExit) as error:
        command.main(argv)
    assert error.value.code == 2


def test_train_rejects_return_scale_for_resume(tmp_path, runners):
    (tmp_path / "checkpoint").write_text('model_checkpoint_path: "ckpt-1"\n')
    with pytest.raises(SystemExit) as error:
        train.main(
            ["--mode=single", "--checkpoint-dir", str(tmp_path), "--return-scale=1"]
        )
    assert error.value.code == 2


@pytest.mark.parametrize(
    "argv,module",
    [
        ([], "placement"),
        (["--num-simulations=0", "--four-wide"], "placement"),
        (["--mode=1v1", "--opponent=other"], "placement_1v1"),
        (["--controller=survival-first", "--mode=1v1"], "survival_first"),
        (["--controller=legacy-attention", "--checkpoint=model"], "survival_first"),
        (
            ["--controller=legacy-attention", "--mode=1v1", "--checkpoint=model"],
            "survival_first",
        ),
    ],
)
def test_demo_dispatch_and_search_defaults(runners, argv, module):
    calls = runners(f"qtris.demo.{module}")
    demo.main(argv)
    (args,) = calls
    assert args.max_game_steps == 512
    if args.controller == "mcts":
        assert args.checkpoint == Path(TRAINING_CHECKPOINT_DIR)
        assert args.num_simulations == (0 if "--num-simulations=0" in argv else None)
        assert args.leaves_per_round is None
    else:
        assert args.opponent is None
        assert args.checkpoint == Path(
            "model"
            if args.controller == "legacy-attention"
            else "checkpoints/survival_first"
        )


@pytest.mark.parametrize(
    "planner,extra,expected_cap",
    [
        (None, [], 512),
        ("reference", ["--pc10-planner"], None),
        ("closed2649", ["--pc10-planner", "closed2649"], None),
        (
            "wildcard197-guarded",
            ["--pc10-planner=wildcard197-guarded", "--max-game-steps=8"],
            8,
        ),
    ],
)
def test_public_demo_preserves_explicit_solo_and_zero_simulations(
    runners, planner, extra, expected_cap
):
    calls = runners("qtris.demo.survival_first")
    checks = []
    runners(
        "qtris.survival.live_pc10", require_checkout=lambda: checks.append("reference")
    )
    runners(
        "qtris.survival.live_wildcard197",
        require_wildcard_checkout=lambda: checks.append("guarded"),
    )
    demo.main(
        [
            "--controller=public-mcts",
            "--mode=single",
            "--checkpoint=model",
            "--num-simulations=0",
            *extra,
        ]
    )
    (args,) = calls
    assert (args.mode, args.num_simulations, args.garbage_chance) == (
        "single",
        0,
        0.0,
    )
    assert args.pc10_planner == planner and args.max_game_steps == expected_cap
    assert checks == (
        []
        if planner is None
        else ["guarded" if planner == "wildcard197-guarded" else "reference"]
    )


def test_datagen_dispatches_default_beam_and_custom_label(runners):
    beam = runners("qtris.data.gen_placement")
    labels = []
    runners("qtris.data.dagger", main_label=labels.append)
    assert datagen.main([]) is None
    assert (
        datagen.main(["--label-states=states", "--save-every=2", "--headless"]) is None
    )
    assert (beam[0].seed, beam[0].num_steps) == (0, 200_000)
    assert (
        beam[0].output == labels[0].output == Path("datasets/tetris_oracle_placement")
    )
    assert (labels[0].label_states, labels[0].save_every, labels[0].headless) == (
        Path("states"),
        2,
        True,
    )


def test_datagen_module_propagates_dagger_failure(runners, monkeypatch):
    calls = []

    def fail(args):
        calls.append(args)
        return 1

    runners("qtris.data.dagger", main=fail)
    monkeypatch.setattr(sys, "argv", ["datagen", "--dagger", "--checkpoint=model"])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(datagen.__file__, run_name="__main__")
    assert error.value.code == 1
    assert calls[0].seed == 10_000_000


@pytest.mark.parametrize("mode", ["--label-states", "--checkpoint"])
@pytest.mark.parametrize("case", ["equal", "parent", "child", "symlink", "temporary"])
def test_datagen_rejects_output_overlapping_input(mode, case, tmp_path, runners):
    source = tmp_path / "input.tmp"
    source.mkdir()
    marker = source / "shard_0"
    marker.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(source, target_is_directory=True)
    output = {
        "equal": source,
        "parent": tmp_path,
        "child": marker,
        "symlink": alias,
        "temporary": tmp_path / "input",
    }[case]
    flags = ["--dagger"] if mode == "--checkpoint" else []

    with pytest.raises(SystemExit) as error:
        datagen.main([*flags, mode, str(source), "--output", str(output)])
    assert error.value.code == 2
    assert marker.is_dir()


@pytest.mark.parametrize(
    "option",
    [
        "--batch-size=0",
        "--num-epochs=-1",
        "--policy-temp=0",
        "--policy-temp=1e-30",
        "--policy-temp=1e30",
        "--policy-temp=nan",
        "--value-anchor=0",
        "--value-anchor=1",
        "--value-anchor=inf",
        "--value-weight=-1",
        "--weight-decay=1e39",
    ],
)
def test_pretrain_rejects_invalid_numerics_before_import(option, runners):
    with pytest.raises(SystemExit) as error:
        pretrain.main([option])
    assert error.value.code == 2


def test_pretrain_resolves_default_dataset_and_keeps_config_defaults(
    tmp_path, monkeypatch, runners
):
    monkeypatch.chdir(tmp_path)
    calls = runners("qtris.pretraining.placement")
    pretrain.main(["--val-dataset", "held-out", "--value-weight=0", "--weight-decay=0"])
    (args,) = calls
    defaults = PretrainConfig()
    assert args.dataset == tmp_path / "datasets/tetris_oracle_placement"
    assert args.val_dataset == tmp_path / "held-out"
    assert (args.num_epochs, args.batch_size, args.value_anchor) == (
        defaults.epochs,
        defaults.batch_size,
        defaults.value_anchor_t,
    )
    assert (args.policy_temp, args.value_weight, args.weight_decay) == (1.0, 0.0, 0.0)


@pytest.mark.parametrize("explicit", [False, True])
def test_pretrain_rejects_held_out_alias(tmp_path, monkeypatch, runners, explicit):
    monkeypatch.chdir(tmp_path)
    dataset = Path("datasets/tetris_oracle_placement")
    dataset.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(dataset, target_is_directory=True)
    training = ["--dataset", str(dataset)] if explicit else []

    with pytest.raises(SystemExit) as error:
        pretrain.main([*training, "--val-dataset", str(alias)])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate", "--chance=1.01"],
        ["evaluate", "--chance=nan"],
        ["evaluate", "--traces=traces", "--chance=0.01"],
        ["train", "--learning-rate=inf"],
        ["train", "--learning-rate=1e-70"],
        ["imitate", "--output=run", "--learning-rate=0"],
        ["imitate", "--output=run", "--epochs=0"],
    ],
)
def test_survival_first_rejects_invalid_numerics_before_import(argv, runners):
    with pytest.raises(SystemExit) as error:
        survival_first.main(argv)
    assert error.value.code == 2


@pytest.mark.parametrize("chance", [[], ["--chance=0"]])
def test_survival_first_accepts_zero_chance_with_traces(chance, runners, capsys):
    calls = []

    def evaluate(args):
        calls.append(args)
        return {"ok": True}

    runners("qtris.survival.experiment", evaluate=evaluate, qualify=None, train=None)
    runners("qtris.survival.imitation_run", imitate=None, review=None)
    survival_first.main(["evaluate", "--traces=traces", *chance])
    (args,) = calls
    assert args.chance == 0 and args.traces == Path("traces")
    assert args.checkpoint == Path("checkpoints/survival_first")
    assert '"ok": true' in capsys.readouterr().out
