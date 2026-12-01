from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from qtris.survival.high_stack_protection import excluded_actions


def candidate(board, keys, *, attack=0, bank=12, dies=False, keep=True):
    return SimpleNamespace(
        after=SimpleNamespace(board=board, known=np.ones_like(board)),
        keys=keys,
        attack_bounds=(attack, attack),
        b2b_bounds=(bank, bank),
        possibly_dies=dies,
        is_keep=keep,
    )


@pytest.fixture
def position():
    board = np.zeros((40, 10), dtype=bool)
    board[23:, [0, 2]] = True
    sealed = board.copy()
    sealed[26:30, 1] = True
    unchanged = board.copy()
    unchanged[38:, 6:8] = True
    tall = board.copy()
    tall[21:23, 4:6] = True
    actions = (
        candidate(sealed, (4, 10)),
        candidate(sealed, (3, 10), bank=13, attack=1),
        candidate(unchanged, (2, 10)),
        candidate(unchanged, (1, 2, 10), bank=-1, attack=20, keep=False),
        candidate(tall, (1, 3, 10), bank=13, attack=1),
        candidate(unchanged, (5, 10), bank=13, attack=1, dies=True),
    )
    counts = {id(board): 0, id(sealed): 10, id(unchanged): 0, id(tall): 0}
    position = SimpleNamespace(
        features=SimpleNamespace(board=board, known=np.ones_like(board)),
        observation=SimpleNamespace(b2b=12, pending=0),
        coverage_complete=True,
        candidates=actions,
    )
    return position, lambda board: counts[id(board)]


def test_only_dominated_sealing_action_is_excluded(position):
    public, count = position
    assert excluded_actions(public, count, perf_counter() + 1) == ((4, 10),)
    public.candidates = public.candidates[:2] + public.candidates[3:]
    assert not excluded_actions(public, count, perf_counter() + 1)


def test_protection_abstains_on_uncertain_or_pending_root(position):
    public, count = position
    assert not excluded_actions(public, count, 0)
    public.observation.pending = 1
    assert not excluded_actions(public, count, perf_counter() + 1)
    public.observation.pending = 0
    public.features.known[0, 0] = False
    assert not excluded_actions(public, count, perf_counter() + 1)
