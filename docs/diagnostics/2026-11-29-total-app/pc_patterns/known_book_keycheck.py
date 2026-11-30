"""Replay known-stream keys through the game core without importing TensorFlow."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from chain_audit import PIECES, payable


def core():
    name = "_qtris_oracle_keycheck"
    package = ModuleType(name)
    package.__path__ = [
        str(Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv")
    ]
    spec = SimpleNamespace(ArraySpec=SimpleNamespace, BoundedArraySpec=SimpleNamespace)
    step = SimpleNamespace(
        TimeStep=SimpleNamespace,
        restart=SimpleNamespace,
        transition=SimpleNamespace,
        termination=SimpleNamespace,
    )
    tensor_lookup = SimpleNamespace(cast=np.asarray, int64=np.int64)
    with patch.dict(
        sys.modules,
        {
            name: package,
            "tensorflow": tensor_lookup,
            "tf_agents.environments": SimpleNamespace(
                py_environment=SimpleNamespace(PyEnvironment=object)
            ),
            "tf_agents.specs": SimpleNamespace(array_spec=spec),
            "tf_agents.trajectories": SimpleNamespace(time_step=step),
        },
    ):
        return import_module(f"{name}.PyTetrisEnv").PyTetrisEnv


def replay(game, environment):
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=game["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    reset = env._reset()
    pieces = reset.observation["pieces"].tolist()
    raw = tuple(map(PIECES.index, game["raw"]))
    cursor = hold = gross = locks = 0
    for segment in game["segments"]:
        for event in segment["steps"]:
            expected = [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
            if pieces != expected:
                raise RuntimeError(
                    f"Reset draw or hold disagrees before lock {locks + 1}"
                )
            keys = np.asarray(event["keys"], dtype=np.int64)
            outcome = env._step(keys)
            rows = ((env._board != 0) * (1 << np.arange(10))).sum(axis=1)
            effects = [
                env._scorer._b2b,
                env._scorer._combo,
                int(outcome.reward["clear"]),
                int(outcome.reward["attack"]),
                int(env._episode_ended),
            ]
            locks += 1
            if effects != event["effect"] or not np.array_equal(rows, event["after"]):
                raise RuntimeError(f"Game-core replay differs at lock {locks}")
            gross += effects[3]
            if keys[0] == 1:
                cursor += int(not hold)
                hold = pieces[0]
            cursor += 1
            pieces = outcome.observation["pieces"].tolist()
    bank = env._scorer._b2b
    if (
        locks != game["completed_locks"]
        or gross != game["gross_attack"]
        or bank != game["terminal_bank"]
        or gross + payable(bank) != game["total_credit"]
        or env._board.any()
        or pieces != [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
    ):
        raise RuntimeError("Final game-core board, public queue or ledger differs")
    return dict(seed=game["seed"], locks=locks, generated=gross, payable=payable(bank))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Expected a fresh report")
    source = args.paths.read_bytes()
    _, *cases = map(json.loads, source.splitlines())
    environment = core()
    rows = [replay(case, environment) for case in cases]
    if "tensorflow" in sys.modules:
        raise RuntimeError("Offline replay imported TensorFlow")
    with args.report.open("x") as report:
        json.dump(
            dict(
                source_sha256=sha256(source).hexdigest(),
                method="Production PyTetrisEnv reset and step with metadata and tensor lookup adapters",
                rows=rows,
            ),
            report,
            indent=2,
        )
        report.write("\n")
    print(len(rows), "zero-garbage game-core key replays verified", flush=True)


if __name__ == "__main__":
    main()
