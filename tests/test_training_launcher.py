import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from qtris.cli.train import main
from qtris.config import TRAINING_CHECKPOINT_DIR


@pytest.mark.parametrize("build_status", [0, 7])
def test_launcher_sources_environment_and_dispatches_current_defaults(
    tmp_path, monkeypatch, build_status
):
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "run_1v1_az.sh"
    shutil.copyfile(root / "scripts/run_1v1_az.sh", script)
    (tmp_path / "tetrisenv").mkdir()
    (tmp_path / ".env").write_text("QTRIS_LAUNCHER_TEST=loaded\n")
    commands = tmp_path / "bin"
    commands.mkdir()
    uv = commands / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'if [ "$2" = python ]; then\n'
        '  printf "%s\\0" "$@" > "$QTRIS_BUILD_CAPTURE"\n'
        '  exit "$QTRIS_BUILD_STATUS"\n'
        "fi\n"
        'test -f "$QTRIS_BUILD_CAPTURE" || exit 9\n'
        'printf "%s\\0" "$@" > "$QTRIS_CAPTURE"\n'
        'printf "%s" "$QTRIS_LAUNCHER_TEST" > "$QTRIS_ENV_CAPTURE"\n'
    )
    uv.chmod(0o755)
    setsid = commands / "setsid"
    setsid.write_text('#!/bin/sh\nexec "$@"\n')
    setsid.chmod(0o755)
    capture, environment = tmp_path / "argv", tmp_path / "environment"
    result = subprocess.run(
        ["bash", str(script)],
        env=dict(
            os.environ,
            PATH=f"{commands}:{os.environ['PATH']}",
            QTRIS_CAPTURE=str(capture),
            QTRIS_ENV_CAPTURE=str(environment),
            QTRIS_BUILD_CAPTURE=str(tmp_path / "build"),
            QTRIS_BUILD_STATUS=str(build_status),
        ),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if build_status:
        assert result.returncode == build_status
        assert not capture.exists() and not (tmp_path / "logs").exists()
        return
    assert result.returncode == 0
    deadline = time.monotonic() + 5
    while not environment.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert environment.read_text() == "loaded"
    assert "Running 1v1 AZ training" in result.stdout
    assert (tmp_path / "build").read_bytes().decode().split("\0")[:-1] == [
        "run",
        "python",
        "setup.py",
        "build_ext",
        "--inplace",
    ]
    argv = capture.read_bytes().decode().split("\0")[:-1]
    assert argv[:2] == ["run", "train"]
    captured = []
    monkeypatch.setattr("qtris.training._1v1_placement_az.main", captured.append)
    monkeypatch.setattr(
        "tf_agents.system.multiprocessing.handle_main", lambda fn, argv: fn(argv)
    )
    monkeypatch.setattr(sys, "argv", argv[1:])
    main()
    args = captured[0]
    assert args.mode == "1v1" and args.checkpoint_dir == TRAINING_CHECKPOINT_DIR
    assert args.init_checkpoint is None and args.wandb
    assert args.num_games == 16 and args.horizon == 64
    assert args.batch_size == 512 and args.num_epochs == 4
    assert args.max_game_steps == 512 and args.eval_interval == 20
    assert args.n_step == 14 and args.q_norm
    assert args.num_simulations == 256 and args.leaves_per_round == 8
    assert args.risk_threshold == 0.1 and args.dirichlet_eps == 0.25
