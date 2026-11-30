import numpy as np
from TetrisEnv.CPublicPC import CPublicPC

from qtris.survival.game import MatchedEnv, PressureLaw


def test_public_pc_witness_plays_exactly_and_uses_only_known_previews():
    solver = CPublicPC()
    games = [MatchedEnv(seed, PressureLaw(), 2) for seed in (5, 42)]
    plans = []
    for game in games:
        game._board[-2, :4] = 1
        game._board[-2:, 6:] = 1
        observation = game.public()
        plan = solver.solve(game._board, observation["pieces"], -1, -1, max_locks=2)
        assert plan.complete and plan.found and len(plan.keys) == 2
        for keys, expected in zip(plan.keys, plan.effects, strict=True):
            played = game.play(keys.astype(np.int64))
            assert tuple(expected) == (
                played.bank,
                played.observation["b2b_combo_garbage"][1],
                played.lines,
                played.attack,
                played.died,
            )
        assert not game._board.any()
        plans.append(plan.keys)
    assert np.array_equal(*plans)


def test_public_pc_reports_impossibility_and_budgets_separately():
    solver = CPublicPC()
    board = np.zeros(40, dtype=np.uint16)
    pieces = (4, 0, 6, 1, 3, 2, 5)
    impossible = solver.solve(board, pieces, -1, -1, max_locks=4, max_nodes=0)
    assert not impossible.found and impossible.complete and impossible.nodes == 0

    node_limited = solver.solve(board, pieces, -1, -1, max_nodes=0)
    assert not node_limited.found and not node_limited.complete
    assert node_limited.limited_by == "nodes" and node_limited.nodes == 0

    time_limited = solver.solve(board, pieces, -1, -1, timeout_ms=0)
    assert not time_limited.found and not time_limited.complete
    assert time_limited.limited_by == "time" and time_limited.nodes == 0
