import numpy as np
from TetrisEnv.CB2BSearch import CB2BSearch
from TetrisEnv.CLockPaths import enumerate_locks

from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.preview import PreviewController


def test_preview_controller_only_uses_revealed_pieces():
    games = [MatchedEnv(seed, PressureLaw(), 1) for seed in (5, 42)]
    observations = [game.public() for game in games]
    assert all(
        np.array_equal(value, observations[1][name])
        for name, value in observations[0].items()
    )

    controller = PreviewController(width=4)
    decisions = []
    for game, observation in zip(games, observations, strict=True):
        position = controller.collect(observation)
        assert controller.last_completed_depth == 5
        candidate, _ = controller.select_fallback(position)
        assert candidate.is_keep and not candidate.possibly_dies
        assert not game.play(candidate.keys).died
        decisions.append(candidate.keys)
    assert decisions[0] == decisions[1]


def test_preview_scores_exclude_bank_breaks_and_count_perfect_clears():
    board = np.zeros((40, 10), dtype=bool)
    board[-1, 4:] = True
    scorer = CB2BSearch()
    for other_cells in (False, True):
        board[-2, -1] = other_cells
        locks = [lock[:4] for lock in enumerate_locks(board, 1, False)]
        depth, scores = scorer.preview_scores(
            board,
            1,
            0,
            [2, 3, 4, 5, 6],
            10,
            -1,
            50,
            [(0, *lock) for lock in locks],
            1,
            4,
            -1,
        )
        clear = locks.index((0, 0, 38, 0))
        assert depth == 1
        if other_cells:
            assert scores[clear] < -1e10
            assert scores.max() > -1e10
        else:
            assert np.argmax(scores) == clear
