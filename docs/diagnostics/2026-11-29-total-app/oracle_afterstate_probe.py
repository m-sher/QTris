"""Check the public controller adapter against exact native rollout features."""

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from distill_preview import digest
from offline_frontier import native_modules
from oracle_afterstate import AfterstatePrior, COLS, collect, pack, ranks
from pc_patterns.chain_audit import PIECES
from public_mcts_labels import canonical


def load_public_controller():
    env = ModuleType("TetrisEnv")
    env.__path__ = [str(Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv")]
    spec = SimpleNamespace(ArraySpec=SimpleNamespace, BoundedArraySpec=SimpleNamespace)
    modules = {
        "TetrisEnv": env,
        "tensorflow": SimpleNamespace(cast=np.asarray, int64=np.int64),
        "tf_agents.environments": SimpleNamespace(
            py_environment=SimpleNamespace(PyEnvironment=object)
        ),
        "tf_agents.specs": SimpleNamespace(array_spec=spec),
        "tf_agents.trajectories": SimpleNamespace(
            time_step=SimpleNamespace(TimeStep=object)
        ),
        "qtris.demo.loading": SimpleNamespace(load_placement_checkpoint=None),
    }
    with patch.dict(sys.modules, modules):
        env.PieceType = import_module("TetrisEnv.Pieces").PieceType
        env.RotationSystem = import_module("TetrisEnv.RotationSystem").RotationSystem
        env.spawn_envelope_blocked = import_module(
            "TetrisEnv.PyTetrisEnv"
        ).spawn_envelope_blocked
        return import_module("qtris.survival.public_mcts")


def compare_slots(position, actual, native, expected):
    by_descriptor = {
        tuple(move): score for move, score in zip(native.moves, expected, strict=True)
    }
    compared = []
    for action, score in zip(position.candidates, actual, strict=True):
        descriptor = int(action.is_hold), *action.placement
        if descriptor in by_descriptor and np.isfinite(score):
            np.testing.assert_allclose(score, by_descriptor[descriptor], atol=2e-6)
            compared.append(descriptor)
    assert len(compared) == np.isfinite(expected).sum()
    return len(compared)


def check_and_time(model, engine, source, graph=None):
    public_mcts = load_public_controller()
    footprints = public_mcts.orientation_footprints()
    predictor = model
    if graph is not None:
        from oracle_graph_prior import CombinedAfterstatePrior

        predictor = CombinedAfterstatePrior(model, graph)
    elapsed, std = [], []
    checked = Counter()
    games = [
        game
        for game in map(json.loads, source.read_text().splitlines())
        if "segments" in game and game["seed"] % 4 == 0
    ]
    for game in games[:6]:
        raw = [PIECES.index(piece) for piece in game["raw"]]
        events = [event for segment in game["segments"] for event in segment["steps"]][
            :30
        ]
        board = np.zeros(40, np.uint16)
        bank = combo = -1
        hold = draw = 0
        controller = public_mcts.Controller()
        for event in events:
            pieces = [raw[draw], hold, *raw[draw + 1 : draw + 6]]
            position = controller.collect(
                dict(
                    board=(board[-24:, None, None] & COLS[None, :, None]) != 0,
                    pieces=pieces,
                    b2b_combo_garbage=(bank, combo, 0),
                )
            )
            assert position.coverage_complete
            actual = predictor(position)
            start = perf_counter()
            offsets = public_mcts.public_prior_offsets(position, predictor, 1)
            adjust = public_mcts.map_root_prior(position, footprints, offsets)
            preparation = perf_counter() - start
            if actual is None:
                assert adjust is None
                checked["abstentions"] += 1
            else:
                native = engine.enumerate([board], [pieces], [bank], [combo])
                expected = model.score(board, pieces, bank, combo, native)
                scored = np.isfinite(expected)
                if graph is not None:
                    correction = graph.offsets(native, np.flatnonzero(scored))
                    expected[scored] += correction
                    checked["graph_corrected_roots"] += bool(np.ptp(correction) > 0)
                checked["actions"] += compare_slots(position, actual, native, expected)
                checked["roots"] += 1
                std.append(np.std(actual[np.isfinite(actual)]))
                shape = (1, len(native.moves))
                logits = np.zeros(shape, np.float32)
                mask = np.ones(shape, bool)
                start = perf_counter()
                adjusted = adjust(logits, mask, native.moves[None, :])
                elapsed.append(preparation + perf_counter() - start)
                assert np.isfinite(adjusted).all() and np.any(adjusted != logits)
                centered = expected[scored] - expected[scored].mean(dtype=np.float64)
                np.testing.assert_allclose(adjusted[0, scored], centered, atol=3e-6)
                np.testing.assert_array_equal(adjusted[0, ~scored], 0)

            keys = canonical(event["keys"])
            swap = keys[0] == 1
            draw += 1 + int(swap and not hold)
            hold = pieces[0] if swap else hold
            bank, combo = event["effect"][:2]
            board = np.asarray(event["after"], np.uint16)
            match = [
                action
                for action in position.candidates
                if action.is_hold == swap
                and np.array_equal(action.after.board, (board[:, None] & COLS) != 0)
                and list(action.after.scalars[[0, 1, 5, 7]]) == event["effect"][:4]
            ]
            controller.commit(
                position, min(match, key=lambda action: action.keys != keys)
            )
    return (
        checked,
        np.percentile(np.multiply(elapsed, 1000), [50, 95, 99]),
        np.median(std),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "external", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--oracle-graph-book", type=Path)
    parser.add_argument("--oracle-graph-prior", type=Path)
    args = parser.parse_args()
    if (args.oracle_graph_book is None) != (args.oracle_graph_prior is None):
        parser.error("Provide both graph book and fitted correction")
    model = AfterstatePrior.from_file(args.model)
    graph = None
    if args.oracle_graph_book is not None:
        from oracle_graph_prior import GraphPrior

        graph = GraphPrior.from_files(
            args.oracle_graph_book,
            args.oracle_graph_prior,
            parent_sha256=digest(args.model),
        )
    engine = native_modules()[0]()
    parity, elapsed, std = check_and_time(model, engine, args.source, graph)
    counts = Counter()
    seeds, phase, ids, dense, base, target = pack(
        list(collect(args.external, counts, engine))
    )
    logits = model.logits(ids, dense)
    logits[~np.isfinite(base)] = -np.inf
    early = phase < 4
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as output:
        json.dump(
            dict(
                parity=parity,
                adapter_ms=elapsed.tolist(),
                median_root_aux_logit_sd=float(std),
                external_seeds=np.unique(seeds).tolist(),
                external_coverage=counts,
                external_early_model=ranks(logits[early], target[early]),
                external_early_geometry=ranks(-base[early], target[early]),
                external_all_model=ranks(logits, target),
            ),
            output,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
