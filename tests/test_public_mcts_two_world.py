import sys
from collections import namedtuple
from contextlib import nullcontext
from dataclasses import dataclass
from enum import IntEnum
from importlib import import_module
from threading import Event, local
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def public_mcts_modules(monkeypatch):
    from qtris import survival

    class Controller:
        max_holes = 50

        def __init__(self, *, single_packet_limit=None):
            self.single_packet_limit = single_packet_limit

        def select_fallback(self, position):
            return position.candidates[0], "keep"

        def commit(self, position, choice):
            self.committed = position, choice

    dependencies = {
        "tensorflow": SimpleNamespace(device=lambda _: nullcontext()),
        "TetrisEnv": SimpleNamespace(
            PieceType=IntEnum(
                "PieceType", dict(N=0, I=1, J=2, L=3, O=4, S=5, T=6, Z=7)
            ),
            RotationSystem=object,
        ),
        "qtris.demo.loading": SimpleNamespace(load_placement_checkpoint=None),
        "qtris.search.placement_mcts": SimpleNamespace(PlacementMCTS=None),
        "qtris.survival.controller": SimpleNamespace(
            _BUDGET=0.100,
            _OUTPUT_RESERVE=0.003,
            _action_order=lambda candidate: candidate.keys,
            _fallback_order=lambda candidate: candidate.keys,
            Controller=Controller,
            Decision=namedtuple(
                "Decision", "candidate reason elapsed coverage missed matched attempted"
            ),
        ),
        "qtris.survival.legacy_attention": SimpleNamespace(
            attention_inputs=lambda p: (p,)
        ),
    }
    # Isolate the two real modules from the fake network and environment dependencies.
    for name in ("public_mcts", "public_mcts_anytime"):
        monkeypatch.delitem(sys.modules, f"qtris.survival.{name}", raising=False)
        monkeypatch.delattr(survival, name, raising=False)
    for name, dependency in dependencies.items():
        monkeypatch.setitem(sys.modules, name, dependency)
    public = import_module("qtris.survival.public_mcts")
    anytime = import_module("qtris.survival.public_mcts_anytime")
    try:
        yield public, anytime
    finally:
        for name in ("public_mcts", "public_mcts_anytime"):
            sys.modules.pop(f"qtris.survival.{name}", None)
            if hasattr(survival, name):
                delattr(survival, name)


def position():
    board = np.zeros((40, 10), dtype=bool)
    pieces = (1, 0, 2, 3, 4, 5, 6)
    return SimpleNamespace(
        features=SimpleNamespace(board=board, known=np.ones_like(board)),
        observation=SimpleNamespace(pieces=pieces, b2b=4, combo=-1, pending=0),
        bag_remainders=(64,),
        history=(np.asarray(pieces),),
        coverage_complete=True,
        candidates=tuple(
            SimpleNamespace(
                is_hold=False,
                is_keep=i < 2,
                possibly_dies=False,
                placement=(0, i, 38, 0),
                keys=(i, 10),
            )
            for i in range(3)
        ),
    )


def test_two_world_roots_preserve_existing_sample_and_public_supply(
    public_mcts_modules,
):
    public, _ = public_mcts_modules
    seen = position()
    first, second = public.public_roots(seen, 50)
    repeat = public.public_roots(seen, 50)
    assert public.public_root(seen, 50)._tetrio_rng._t == 1_999_608_421
    assert first._tetrio_rng._t == 1_999_608_421
    assert second._tetrio_rng._t != first._tetrio_rng._t
    assert [root._tetrio_rng._t for root in (first, second)] == [
        root._tetrio_rng._t for root in repeat
    ]
    for root in (first, second):
        assert root._board is seen.features.board
        assert root._active_piece.piece_type.value == 1 and root._hold_piece.value == 0
        assert [kind.value for kind in root._queue] == [2, 3, 4, 5, 6]
        assert [kind.value for kind in root._next_bag] == [7]


def test_two_world_classes_sum_distinct_slots_and_obey_both_gates(public_mcts_modules):
    _, anytime = public_mcts_modules
    slots = [{0: 0, 1: 0, 2: 1, 3: 2}, {0: 1, 1: 2, 2: 0, 3: 3}]
    visits = np.asarray([[3, 4, 8, 1], [40, 4, 0, 22]])
    gates = np.asarray([[True, True, False, True], [True, True, True, True]])

    def rank(index):
        return index

    assert anytime._two_world_winner(slots, visits, gates, [False, False], rank) == 0
    gates[0, 1] = False
    assert anytime._two_world_winner(slots, visits, gates, [False, False], rank) == 2
    gates[1, 1] = False
    gates[1, 2] = False
    assert anytime._two_world_winner(slots, visits, gates, [False, False], rank) is None
    assert anytime._two_world_winner(slots, visits, gates, [True, False], rank) is None


def test_full_leaf_vote_requires_eligibility_in_every_world(public_mcts_modules):
    _, anytime = public_mcts_modules
    slots = [{0: 0, 1: 0, 2: 1}, {0: 1, 1: 0}, {0: 0, 1: 1}]
    visits = np.asarray([[3, 4, 8], [10, 0, 0], [12, 0, 0]])
    gate = np.asarray([[True, True, True], [True, True, False], [True, True, False]])
    assert anytime._world_winner(slots, visits, gate, [False] * 3, int) == 0
    gate[2, 0] = False
    assert anytime._world_winner(slots, visits, gate, [False] * 3, int) == 1
    gate[1, 0] = False
    assert anytime._world_winner(slots, visits, gate, [False] * 3, int) is None


@pytest.mark.parametrize("full_leaf", [False, True])
def test_two_world_worker_maps_batched_root_heads(
    public_mcts_modules, monkeypatch, full_leaf
):
    public, anytime = public_mcts_modules
    clock = local()
    monkeypatch.setattr(
        anytime, "perf_counter", lambda: getattr(clock, "now", None) or perf_counter()
    )

    @dataclass
    class Config:
        num_simulations: int = 256
        leaves_per_round: int = 16
        total_attack_credit: bool = True

    class Searcher:
        def __init__(self, net, cfg):
            self.net = net
            self.cfg = cfg
            self.last_stats = {"round_budget_stopped": False}
            self.network_batches = []
            self.searches = 0

        def _net_eval(self, *inputs):
            self.network_batches.append(self._fullb)
            risk = np.zeros((1, 128, 24), dtype=np.float32)
            risk[0, 0] = 0.1
            risk[0, 1] = 0.2
            scores = np.zeros((1, 128), dtype=np.float32)
            scores[0, :3] = (5, 4, 30)
            return scores, np.asarray([0.75], np.float32), risk

        def search(
            self,
            roots,
            scale,
            temperature,
            *,
            deadline,
            root_evaluator,
            on_round,
            round_timing,
            round_gate_masks,
        ):
            self.searches += 1
            assert (self.cfg.num_simulations, self.cfg.leaves_per_round) == (
                (256, 16) if full_leaf else (128, 8)
            )
            assert len(roots) == 2 and round_gate_masks and self.cfg.total_attack_credit
            assert (scale, temperature) == (2, 0.0)
            assert deadline > perf_counter()
            mask = np.zeros((2, 128), dtype=bool)
            mask[:, :3] = True
            descriptors = np.full((2, 128, 5), -1)
            descriptors[:, :3] = [
                [[0, 0, col, 38, 0] for col in (1, 0, 2)],
                [[0, 0, col, 38, 0] for col in (2, 1, 0)],
            ]
            scores, value, risk = root_evaluator((mask,), descriptors)
            assert (scores.shape, value.shape, risk.shape) == (
                (2, 128),
                (2,),
                (2, 128, 24),
            )
            np.testing.assert_array_equal(scores[:, :3], [[4, 5, -1e9], [-1e9, 4, 5]])
            np.testing.assert_array_equal(value, [0.75, 0.75])
            np.testing.assert_allclose(risk[:, :3, -1], [[0.2, 0.1, 1], [1, 0.2, 0.1]])
            visits = np.zeros((2, 128), dtype=np.int32)
            visits[:, :3] = [[5, 3, 0], [8, 5, 2]]
            native_result = (None, visits, descriptors, [False, False], None)
            gates = mask.copy()
            gates[1, 1] = False
            on_round(native_result, np.asarray([8, 15]), gates)
            gates[1, 1] = True
            gates[1, 2] = False
            clock.now = deadline + 0.001
            try:
                on_round(native_result, np.asarray([16, 23]), gates)
            finally:
                del clock.now

    monkeypatch.setattr(public, "PlacementMCTS", Searcher)
    fixed = SimpleNamespace(
        device="/CPU:0",
        return_scale=2,
        root_prior=None,
        searcher=Searcher(object(), Config()),
        footprints={(1, 0): (0, ((0, 0),))},
    )
    player = public.anytime_from_fixed(fixed, 90, worlds=2, full_leaf_worlds=full_leaf)
    try:
        start = perf_counter()
        seen = position()
        decision = player.decide_from_position(
            seen, started=start, deadline=start + 0.09
        )
        assert decision.candidate is seen.candidates[0]
        assert decision.reason == "anytime_mcts"
        assert player.last_completed_simulations == 23
        assert player.searcher.searches == 1
        assert player.searcher.network_batches == ([1, 32, 1] if full_leaf else [1, 1])
        assert player.searcher.net is fixed.searcher.net
        assert player.committed == (seen, decision.candidate)
        assert (
            fixed.searcher.cfg.num_simulations,
            fixed.searcher.cfg.leaves_per_round,
        ) == (256, 16)
        if full_leaf:
            first, late = player.last_full_leaf_search["rounds"]
            assert first["accepted"] and first["simulations"] == [8, 15]
            assert not late["accepted"] and late["simulations"] == [16, 23]
        else:
            assert player.last_full_leaf_search is None
    finally:
        player.close()


@pytest.mark.parametrize("search_pending", [False, True])
def test_focused_worker_admits_one_native_slot_per_public_class(
    public_mcts_modules, search_pending
):
    public, anytime = public_mcts_modules

    class Searcher:
        cfg = SimpleNamespace(root_halving_candidates=4, num_simulations=32)
        last_stats = {"round_budget_stopped": False}

        def _net_eval(self, *_inputs):
            scores = np.zeros((1, 128), np.float32)
            scores[0, :3] = (3, 2, 100)
            return scores, np.zeros(1, np.float32), None

        def search(self, roots, _, temperature, *, root_evaluator, on_round, **budget):
            assert len(roots) == 1 and temperature == 0
            assert [r for r, _, _ in roots[0]._garbage_queue] == (
                [3, 1] if search_pending else []
            )
            assert budget["deadline"] > perf_counter()
            masks = np.zeros((1, 128), dtype=bool)
            masks[0, :4] = True
            descriptors = np.full((1, 128, 5), -1, np.int32)
            descriptors[0, :4] = [[0, 0, c, 38, 0] for c in (0, 0, 1, 2)]
            logits, value, risk, admitted = root_evaluator((masks,), descriptors)
            assert value.shape == (1,) and risk is None
            np.testing.assert_array_equal(logits[0, :4], [3, 3, 2, -1e9])
            np.testing.assert_array_equal(np.flatnonzero(admitted), [0, 2])
            visits = np.zeros_like(logits)
            visits[0, :4] = (6, 0, 2, 0)
            incumbent = np.zeros_like(logits)
            incumbent[0, 2] = 1
            on_round((incumbent, visits, descriptors, [False], None), np.array([8]))

    player = anytime.AnytimePublicMCTSController(
        Searcher(),
        1,
        public.public_root,
        lambda pieces, descriptor: public.placement_key(
            pieces, descriptor, {(1, 0): (0, ((0, 0),))}
        ),
        device="/CPU:0",
        single_packet_limit=4 if search_pending else None,
        search_pending_packets=search_pending,
    )
    try:
        state = position()
        if search_pending:
            state.observation.pending = 4
            state.pending_packets = (3, 1)
            roots = public.public_roots(state, 50)
            queues = [root._garbage_queue for root in roots]
            assert all([n for n, _, _ in queue] == [3, 1] for queue in queues)
            assert all(
                0 <= col < 10 and timer == 1 for q in queues for _, col, timer in q
            )
            assert queues[0] != queues[1]
            assert queues == [r._garbage_queue for r in public.public_roots(state, 50)]
            state.pending_packets = (2, 1)
            assert not public.known_uniform_packets(state)
            with pytest.raises(ValueError, match="known packets"):
                public.public_root(state, 50)
            state.pending_packets = (3, 1)
        started = perf_counter()
        decision = player.decide_from_position(
            state, started=started, deadline=started + 0.09
        )
        assert decision.candidate is state.candidates[1]
        assert decision.reason == "anytime_mcts"
        assert player.last_completed_simulations == 8
    finally:
        player.close()


def test_public_exclusion_applies_to_prior_and_exact_fallback(public_mcts_modules):
    _, anytime = public_mcts_modules

    class Searcher:
        cfg = SimpleNamespace(num_simulations=0)

        def _net_eval(self, *_inputs):
            logits = np.zeros((1, 128), dtype=np.float32)
            logits[0, 0] = 100
            return logits, np.zeros(1, dtype=np.float32), None

    player = anytime.AnytimePublicMCTSController(
        Searcher(),
        1,
        None,
        None,
        device="/CPU:0",
    )
    try:
        state = position()
        blocked = (state.candidates[0].keys,)
        start = perf_counter()
        prior = player.decide_from_position(
            state,
            started=start,
            deadline=start + 0.09,
            excluded_keys=blocked,
        )
        assert prior.reason == "anytime_prior"
        assert prior.candidate is state.candidates[1]
        fallback = player.decide_from_position(
            state,
            started=start,
            deadline=start,
            excluded_keys=blocked,
        )
        assert fallback.reason == "keep"
        assert fallback.candidate is state.candidates[1]
        baseline = player.decide_from_position(state, started=start, deadline=start)
        assert baseline.candidate is state.candidates[0]
    finally:
        player.close()


def surge_position():
    state = position()
    state.pending_packets = ()
    for index, action in enumerate(state.candidates):
        action.pre_push_board = np.zeros((40, 10), dtype=bool)
        action.pre_push_board[-(22 if index < 2 else 20) :, 0] = True
        action.breaks = index == 2
        action.b2b_bounds = (4, 4) if index < 2 else (-1, -1)
        action.attack_bounds = (0, 0) if index < 2 else (6, 6)
    return state


def test_emergency_surge_checks_all_safe_keeps_and_the_output_deadline(monkeypatch):
    from qtris.survival import emergency_surge

    state = surge_position()
    chosen, keep, spend = state.candidates
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(emergency_surge, "perf_counter", lambda: clock.now)

    def holes(_board):
        return 0

    select = emergency_surge.surge_choice
    assert select(state, chosen, 0.3999, holes, 0.003) is None
    assert select(state, chosen, 0.4, holes, 0.003) is spend
    keep.pre_push_board[-22, 0] = False
    state.candidates = chosen, spend, keep
    assert select(state, chosen, 0.8, holes, 0.003) is None
    keep.possibly_dies = True
    assert select(state, chosen, 0.8, holes, 0.003) is spend
    tied_spend = SimpleNamespace(**vars(spend))
    tied_spend.keys = (1, 10)
    state.candidates = chosen, spend, keep, tied_spend
    assert select(state, chosen, 0.8, holes, 0.003) is tied_spend
    state.candidates = chosen, spend, keep
    spend.attack_bounds = (6, 7)
    assert select(state, chosen, 0.8, holes, 0.003) is None
    spend.attack_bounds = (6, 6)
    state.pending_packets = None
    assert select(state, chosen, 0.8, holes, 0.003) is None
    state.pending_packets = ()
    state.features.known[0, 0] = False
    assert select(state, chosen, 0.8, holes, 0.003) is None
    state.features.known[0, 0] = True

    def slow_holes(board):
        clock.now += 0.001
        return holes(board)

    assert select(state, chosen, 0.8, slow_holes, 0.003) is None


def test_emergency_surge_uses_current_prior_only_and_commits_once(public_mcts_modules):
    _, anytime = public_mcts_modules
    timed_out = Event()

    class Searcher:
        cfg = SimpleNamespace(num_simulations=0)
        last_stats = {"round_budget_stopped": False}

        def _net_eval(self, root, *_):
            logits = np.zeros((1, 128), dtype=np.float32)
            risk = np.full((1, 128, 24), 0.8, dtype=np.float32)
            if isinstance(root, SimpleNamespace):
                logits[0, root.preferred] = 1
                risk[0, 1] = 0.1
                if root.blocked:
                    timed_out.wait(1)
            return logits, np.zeros(1, dtype=np.float32), risk

        def search(self, *_args, root_evaluator, on_round, **_kwargs):
            legal = np.zeros((1, 128), dtype=bool)
            legal[0, :2] = True
            descriptors = np.full((1, 128, 5), -1, dtype=np.int32)
            descriptors[0, :2] = [[0, 0, col, 38, 0] for col in range(2)]
            root_evaluator((legal,), descriptors)
            visits = np.zeros((1, 128), dtype=np.int32)
            visits[0, 1] = 1
            on_round((visits, visits, descriptors, np.zeros(1), None), np.array([1]))

    player = anytime.AnytimePublicMCTSController(
        Searcher(),
        1,
        lambda *_: None,
        lambda _pieces, desc: desc,
        device="/CPU:0",
        single_packet_limit=4,
        emergency_surge=True,
    )
    player._holes = SimpleNamespace(count_holes=lambda _: 0)
    committed = []
    player.commit = lambda p, c: committed.append((p, c))

    def play(preferred, *, blocked=False, budget=0.09):
        state = surge_position()
        state.preferred, state.blocked = preferred, blocked
        start = perf_counter()
        decision = player.decide_from_position(
            state, started=start, deadline=start + budget
        )
        assert committed[-1] == (state, decision.candidate)
        return decision

    try:
        assert play(0).reason == "anytime_emergency_surge"
        assert player.last_emergency_surge["chosen_keys"] == (0, 10)
        assert play(0, blocked=True, budget=0.015).reason == "anytime_exact_fallback"
        assert play(0).reason == "anytime_worker_busy"
        timed_out.set()
        player._job.result()
        assert play(1).reason == "anytime_prior"
        assert player.last_emergency_surge is None
        player.searcher.cfg.num_simulations = 1
        assert play(0).reason == "anytime_mcts"
        assert player.last_emergency_surge is None
        assert [candidate.keys for _, candidate in committed] == [
            (2, 10),
            (0, 10),
            (0, 10),
            (1, 10),
            (1, 10),
        ]
    finally:
        timed_out.set()
        player.close()
