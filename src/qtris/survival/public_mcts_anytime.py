"""Bound a public MCTS decision to completed rounds and exact executable keys."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from time import perf_counter

import numpy as np
import tensorflow as tf

from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY, MODEL_ROWS
from qtris.search.cmcts import RISK_HORIZON

from .controller import (
    _BUDGET,
    _OUTPUT_RESERVE,
    Controller,
    Decision,
    _action_order,
    _fallback_order,
)
from .emergency_surge import surge_choice, surge_root
from .legacy_attention import attention_inputs
from .public_mcts import known_uniform_packets


@dataclass
class RoundTiming:
    round_seconds: float
    finalization_seconds: float = 0.003

    def start_search(self):
        self.round_seconds = max(0.002, self.round_seconds * 0.85)
        self.finalization_seconds = max(0.003, self.finalization_seconds * 0.85)

    def fits(self, remaining):
        return remaining >= self.round_seconds + self.finalization_seconds

    def observe_round(self, elapsed):
        self.round_seconds = max(
            0.002, self.round_seconds * 0.92, 1.25 * elapsed + 0.001
        )

    def observe_finalization(self, elapsed):
        self.finalization_seconds = max(
            0.003, self.finalization_seconds * 0.92, 1.25 * elapsed + 0.001
        )


@dataclass(frozen=True)
class _RootRisk:
    ready: float
    h24: tuple[float, ...]


def _batch_root(placement_key, public, admitted, root_slots, scores, values, risks):
    def evaluate(native, descriptors):
        mask = native[-1]
        logits = np.full(mask.shape, -1e9, dtype=np.float32)
        mapped_risks = (
            np.ones((len(mask), *risks.shape[1:]), dtype=risks.dtype)
            if risks is not None
            else None
        )
        for tree, row in enumerate(mask):
            slots = {}
            for slot in np.flatnonzero(row):
                key = placement_key(public, tuple(map(int, descriptors[tree, slot])))
                if key in admitted:
                    index = admitted[key]
                    slots[slot] = index
                    logits[tree, slot] = scores[index]
                    if mapped_risks is not None:
                        mapped_risks[tree, slot] = risks[0, index]
            root_slots.append(slots)
        return logits, np.repeat(values, len(mask), axis=0), mapped_risks

    return evaluate


def _two_world_winner(root_slots, visits, eligible, dead, order):
    """Sum committed visits over physical classes eligible in both worlds."""
    if len(root_slots) != 2:
        return None
    return _world_winner(root_slots, visits, eligible, dead, order)


def _world_winner(root_slots, visits, eligible, dead, order):
    if not root_slots or np.any(dead):
        return None
    totals = []
    for mapping, counts, gate in zip(root_slots, visits, eligible, strict=True):
        by_action = {}
        for slot, index in mapping.items():
            if gate[slot]:
                by_action[index] = by_action.get(index, 0) + counts[slot]
        totals.append(by_action)
    shared = set(totals[0]).intersection(*totals[1:])
    sums = {index: sum(by_action[index] for by_action in totals) for index in shared}
    return min(
        (index for index in sums if sums[index]),
        key=lambda index: (-sums[index], order(index)),
        default=None,
    )


class AnytimePublicMCTSController(Controller):
    """Choose from public search results delivered before key serialization."""

    def __init__(
        self,
        searcher,
        return_scale,
        root_builder,
        placement_key,
        *,
        device,
        search_budget_ms=90.0,
        root_offsets=None,
        root_logit_scale=1.0,
        worlds=1,
        full_leaf_worlds=False,
        single_packet_limit=None,
        search_pending_packets=False,
        emergency_surge=False,
    ):
        super().__init__(single_packet_limit=single_packet_limit)
        self.search_pending_packets = search_pending_packets
        if emergency_surge and single_packet_limit != 4:
            raise ValueError("Emergency surge requires the uniform 1–4-row law")
        self.emergency_surge = emergency_surge
        self.last_emergency_surge = None
        if not 0 < search_budget_ms <= 100:
            raise ValueError("Search budget must be in (0, 100] milliseconds")
        self.search_budget = min(search_budget_ms / 1000, _BUDGET - _OUTPUT_RESERVE)
        self.searcher = searcher
        self.return_scale = return_scale
        self.root_builder = root_builder
        self.placement_key = placement_key
        self.root_offsets = root_offsets
        if not np.isfinite(root_logit_scale) or root_logit_scale <= 0:
            raise ValueError("Root logit scale must be finite and positive")
        self.root_logit_scale = root_logit_scale
        self.worlds = worlds
        self.full_leaf_worlds = full_leaf_worlds
        self.last_full_leaf_search = None
        self.root_halving = getattr(searcher.cfg, "root_halving_candidates", 0)
        if self.root_halving and worlds != 1:
            raise ValueError("Root halving requires one public determinization")
        self.device = device
        self.last_completed_simulations = 0
        self.last_round_budget_limited = False
        self._round_timing = RoundTiming(0.008 if "GPU" in device else 0.025)
        self.timing_probe = None
        self._job = None
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="public-mcts"
        )
        try:
            self._worker.submit(self._warm_prior).result()
        except BaseException:
            self.close()
            raise

    def _warm_prior(self):
        with tf.device(self.device):
            batches = (1, 16 * self.worlds) if self.full_leaf_worlds else (1,)
            for batch in batches:
                self.searcher._fullb = batch
                self.searcher._net_eval(
                    np.zeros((batch, MODEL_ROWS, 10, 1), dtype=np.float32),
                    np.ones((batch, 7), dtype=np.int64),
                    np.zeros((batch, 3), dtype=np.float32),
                    np.zeros((batch, MCTS_CANDIDATE_CAPACITY, 18), dtype=np.float32),
                    np.ones((batch, MCTS_CANDIDATE_CAPACITY), dtype=bool),
                )

    def close(self):
        self._worker.shutdown(cancel_futures=True)
        if self._job is not None and not self._job.cancelled():
            self._job.result()

    def _search(self, position, candidates, deadline, updates):
        if perf_counter() >= deadline:
            return
        inputs = attention_inputs(position)
        self.searcher._fullb = 1
        with tf.device(self.device):
            logits, values, risks = self.searcher._net_eval(*inputs)
            scores = logits[0]
            if self.root_logit_scale != 1.0:
                scores = scores * self.root_logit_scale
            offsets = (
                self.root_offsets(position) if self.root_offsets is not None else None
            )
            if offsets is not None:
                scores = scores.copy()
                scores[: len(offsets)] += offsets
            if not np.isfinite(scores[candidates]).all():
                return

            def order(i):
                return -float(scores[i]), _action_order(position.candidates[i])

            prior = min(candidates, key=order)
            ready = perf_counter()
            if (
                self.emergency_surge
                and ready < deadline
                and surge_root(position)
                and risks is not None
                and risks.shape == (1, MCTS_CANDIDATE_CAPACITY, RISK_HORIZON)
            ):
                updates.put(
                    _RootRisk(ready, tuple(risks[0, : len(position.candidates), -1]))
                )
            updates.put((ready, prior, 0))
            if (
                not self.searcher.cfg.num_simulations
                or not np.isfinite(values).all()
                or perf_counter() >= deadline
            ):
                return

            public = position.observation.pieces
            admitted = {}
            for index in sorted(candidates, key=order):
                action = position.candidates[index]
                key = self.placement_key(
                    public, (int(action.is_hold), *action.placement)
                )
                admitted.setdefault(key, index)
            root_slots = {}

            def evaluate_root(native, descriptors):
                mask = native[-1]
                native_logits = np.full(mask.shape, -1e9, dtype=np.float32)
                native_risks = np.ones_like(risks) if risks is not None else None
                if self.root_halving:
                    admitted_mask = np.zeros_like(mask)
                    represented = set()
                for slot in np.flatnonzero(mask[0]):
                    key = self.placement_key(
                        public, tuple(map(int, descriptors[0, slot]))
                    )
                    if key in admitted:
                        index = admitted[key]
                        root_slots[slot] = index
                        native_logits[0, slot] = scores[index]
                        if native_risks is not None:
                            native_risks[0, slot] = risks[0, index]
                        if self.root_halving and index not in represented:
                            admitted_mask[0, slot] = True
                            represented.add(index)
                if self.root_halving:
                    return native_logits, values, native_risks, admitted_mask
                return native_logits, values, native_risks

            def publish_round(result, complete):
                pi, visits, _, dead, _ = result
                candidates = [
                    slot
                    for slot in root_slots
                    if pi[0, slot] > 0 and visits[0, slot] > 0
                ]
                chosen = None
                if candidates and not dead[0]:
                    slot = min(
                        candidates,
                        key=lambda i: (-float(visits[0, i]), order(root_slots[i])),
                    )
                    chosen = root_slots[slot]
                updates.put((perf_counter(), chosen, int(complete[0])))

            options = {}
            if self.worlds > 1:
                batch_slots = []
                evaluate_root = _batch_root(
                    self.placement_key,
                    public,
                    admitted,
                    batch_slots,
                    scores,
                    values,
                    risks,
                )

                def publish_round(result, complete, eligible):
                    _, visits, _, dead, _ = result
                    if self.full_leaf_worlds:
                        chosen = _world_winner(
                            batch_slots, visits, eligible, dead, order
                        )
                        updates.put(
                            (
                                perf_counter(),
                                chosen,
                                int(complete.sum()),
                                tuple(complete),
                            )
                        )
                        return
                    chosen = _two_world_winner(
                        batch_slots, visits, eligible, dead, order
                    )
                    ready = perf_counter()
                    if chosen is None:
                        updates.put((ready, None, 0))
                    updates.put((ready, chosen, int(complete.sum())))

                roots = self.root_builder(position, self.max_holes)
                options["round_gate_masks"] = True
            else:
                roots = [self.root_builder(position, self.max_holes)]
            self._round_timing.start_search()
            self.searcher.search(
                roots,
                self.return_scale,
                0.0,
                deadline=deadline,
                root_evaluator=evaluate_root,
                on_round=publish_round,
                round_timing=self._round_timing,
                **options,
            )
            return self.searcher.last_stats["round_budget_stopped"]

    def decide(self, observation):
        started = perf_counter()
        deadline = started + self.search_budget
        position = self.collect(observation, deadline=deadline)
        return self.decide_from_position(position, started=started, deadline=deadline)

    def decide_from_position(self, position, *, started, deadline, excluded_keys=()):
        """Choose and commit using an already collected position and absolute budget."""
        choice, reason = self.select_fallback(position)
        if excluded_keys and reason == "keep":
            excluded_keys = frozenset(excluded_keys)
            if choice is not None and choice.keys in excluded_keys:
                replacement = min(
                    (
                        candidate
                        for candidate in position.candidates
                        if candidate.is_keep
                        and not candidate.possibly_dies
                        and candidate.keys not in excluded_keys
                    ),
                    key=_fallback_order,
                    default=None,
                )
                if replacement is None:
                    excluded_keys = ()
                else:
                    choice = replacement
        else:
            excluded_keys = ()
        timing = self.timing_probe
        if timing is not None:
            timing.mark("exact_gate_ready")
        attempted = matched = False
        self.last_completed_simulations = 0
        self.last_round_budget_limited = False
        self.last_full_leaf_search = None
        self.last_emergency_surge = None
        if self.full_leaf_worlds:
            self.last_full_leaf_search = dict(
                cutoff_ms=1000 * (deadline - started),
                rounds=[],
                worker_outlived_cutoff=False,
            )
        if (
            reason in {"keep", "inactive"}
            and position.coverage_complete
            and position.features.known.all()
            and (
                not position.observation.pending
                or self.search_pending_packets
                and known_uniform_packets(position)
            )
            and position.bag_remainders
            and len(position.candidates) <= MCTS_CANDIDATE_CAPACITY
            and perf_counter() < deadline
        ):
            if self._job is not None and not self._job.done():
                reason = "anytime_worker_busy"
                if timing is not None:
                    timing.note_busy_worker()
            else:
                if self._job is not None:
                    self._job.result()
                indices = [
                    i
                    for i, action in enumerate(position.candidates)
                    if action.is_keep
                    and not action.possibly_dies
                    and action.keys not in excluded_keys
                ]
                if indices:
                    updates = SimpleQueue()
                    attempted = True
                    work = self._search
                    if timing is not None:
                        work = timing.bind_worker(work)
                    self._job = self._worker.submit(
                        work, position, indices, deadline, updates
                    )
                    if timing is not None:
                        timing.mark("worker_wait_start")
                    try:
                        self.last_round_budget_limited = bool(
                            self._job.result(
                                timeout=max(0.0, deadline - perf_counter())
                            )
                        )
                    except TimeoutError:
                        if self.full_leaf_worlds:
                            self.last_full_leaf_search["worker_outlived_cutoff"] = True
                    if timing is not None:
                        timing.mark("worker_wait_end")
                    prior, searched = None, None
                    root_risk = None
                    while True:
                        try:
                            update = updates.get_nowait()
                        except Empty:
                            break
                        if isinstance(update, _RootRisk):
                            if update.ready <= deadline:
                                root_risk = update.h24
                            continue
                        at, index, simulations, *world_counts = update
                        if world_counts:
                            self.last_full_leaf_search["rounds"].append(
                                dict(
                                    ready_ms=1000 * (at - started),
                                    accepted=at <= deadline,
                                    simulations=[int(n) for n in world_counts[0]],
                                    keys=position.candidates[index].keys
                                    if index is not None
                                    else None,
                                )
                            )
                        if at <= deadline:
                            if simulations:
                                searched = index
                                self.last_completed_simulations = simulations
                            else:
                                prior = index
                    if searched is not None:
                        choice, reason, matched = (
                            position.candidates[searched],
                            "anytime_mcts",
                            True,
                        )
                    elif prior is not None:
                        choice, reason, matched = (
                            position.candidates[prior],
                            "anytime_prior",
                            True,
                        )
                    else:
                        reason = "anytime_exact_fallback"
                    index = searched if searched is not None else prior
                    if (
                        self.emergency_surge
                        and root_risk is not None
                        and index is not None
                    ):
                        h24 = float(root_risk[index])
                        alternate = surge_choice(
                            position, choice, h24, self._holes.count_holes, deadline
                        )
                        if alternate is not None:
                            self.last_emergency_surge = dict(
                                chosen_keys=choice.keys, chosen_h24=h24, source=reason
                            )
                            choice, reason = alternate, "anytime_emergency_surge"
        if choice is not None:
            self.commit(position, choice)
        if self.full_leaf_worlds:
            self.last_full_leaf_search.update(
                reason=reason, budget_limited=self.last_round_budget_limited
            )
        elapsed = perf_counter() - started
        return Decision(
            choice,
            reason,
            1000 * elapsed,
            position.coverage_complete,
            elapsed > _BUDGET,
            matched,
            attempted,
        )
