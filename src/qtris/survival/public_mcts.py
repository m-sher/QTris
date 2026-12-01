"""Search QTris from reconstructed public observations and compatible bag samples."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import gc
from hashlib import sha256
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from TetrisEnv import PieceType, RotationSystem

from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY, MODEL_ROWS
from qtris.demo.loading import load_placement_checkpoint
from qtris.search.cmcts import MAX_GARB_ENTRIES
from qtris.search.placement_mcts import PlacementMCTS

from .controller import Controller, Decision


DEADLINE_MS = 100


def known_uniform_packets(position):
    packets = getattr(position, "pending_packets", None)
    return (
        bool(packets)
        and len(packets) <= MAX_GARB_ENTRIES
        and all(1 <= n <= 4 for n in packets)
        and sum(packets) == position.observation.pending
    )


def _public_root_seed(position):
    if not position.features.known.all() or (
        position.observation.pending and not known_uniform_packets(position)
    ):
        raise ValueError(
            "Public MCTS needs a known zero-pending board or known packets"
        )
    if not position.bag_remainders:
        raise ValueError("No bag remainder is compatible with the public history")
    digest = sha256(b"qtris-public-mcts-determinization-v1")
    for event in position.history:
        digest.update(np.asarray(event, dtype="<f4").tobytes())
    digest.update(bytes(position.bag_remainders))
    return digest.digest()


def _sample_public_root(position, max_holes, seed):
    rng = Random(seed)
    remainder = rng.choice(position.bag_remainders)
    upcoming = [PieceType(i) for i in range(1, 8) if remainder & (1 << (i - 1))]
    rng.shuffle(upcoming)

    observation = position.observation
    active, hold, *preview = map(PieceType, observation.pieces)
    packets = []
    if observation.pending:
        holes = Random(sha256(b"qtris-public-packet-holes-v1" + seed).digest())
        # With one-lock delay the next non-clear makes every present packet eligible.
        packets = [(n, holes.randrange(10), 1) for n in position.pending_packets]
    return SimpleNamespace(
        _board=position.features.board,
        _active_piece=SimpleNamespace(piece_type=active),
        _hold_piece=hold,
        _queue=preview,
        _next_bag=upcoming,
        _tetrio_rng=SimpleNamespace(_t=rng.randrange(1, 2_147_483_647)),
        _scorer=SimpleNamespace(_b2b=observation.b2b, _combo=observation.combo),
        _garbage_queue=packets,
        _queue_size=len(preview),
        _garbage_push_delay=1,
        _max_holes=max_holes,
        _max_len=15,
    )


def public_root(position, max_holes):
    """Construct a CMCTS input from the reconstructed board and a hypothetical bag."""
    return _sample_public_root(position, max_holes, _public_root_seed(position))


def public_roots(position, max_holes):
    """Sample two independent compatible futures from the same public position."""
    first = _public_root_seed(position)
    second = sha256(b"qtris-public-mcts-determinization-second-v1" + first).digest()
    return [_sample_public_root(position, max_holes, seed) for seed in (first, second)]


def public_world_seeds(position, worlds):
    """Return the public bag seed prefix used by the full-budget teacher."""
    first = _public_root_seed(position)
    return [
        first,
        sha256(b"qtris-public-mcts-determinization-second-v1" + first).digest(),
        *[
            sha256(
                b"qtris-public-mcts-offline-eight-world-v1" + bytes([i]) + first
            ).digest()
            for i in range(2, worlds)
        ],
    ][:worlds]


def orientation_footprints():
    orientations = RotationSystem().orientations
    footprints = {}
    for value in range(1, 8):
        for rot, cells in enumerate(orientations[PieceType(value)]):
            origin = cells.min(axis=0)
            shape = tuple(sorted(map(tuple, (cells - origin).tolist())))
            footprints[value, rot] = int(origin[0]), shape
    return footprints


def placement_key(pieces, descriptor, footprints):
    hold, rotation, column, row, spin = descriptor
    piece = (pieces[1] or pieces[2]) if hold else pieces[0]
    offset, shape = footprints[piece, rotation]
    return hold, column, row + offset, shape, spin


def public_prior_offsets(position, predictor, weight):
    """Center injected logit offsets over the scored executable keep candidates."""
    if predictor is None or weight == 0:
        return None
    predictions = predictor(position)
    if predictions is None:
        return None
    predictions = np.asarray(predictions, np.float32)
    if predictions.shape != (len(position.candidates),):
        raise ValueError("Expected one public prior score per candidate")
    admitted = np.asarray(
        [action.is_keep and not action.possibly_dies for action in position.candidates]
    )
    valid = admitted & np.isfinite(predictions)
    if not np.any(valid):
        return None
    scores = predictions[valid]
    offsets = np.zeros_like(predictions)
    offsets[valid] = weight * (scores - scores.mean(dtype=np.float64))
    return offsets


def map_root_prior(position, footprints, offsets):
    """Map executable public offsets to their native root placement slots."""
    if offsets is None:
        return None
    pieces = position.observation.pieces
    bonus = {}
    for action, offset in zip(position.candidates, offsets, strict=True):
        if action.is_keep and not action.possibly_dies:
            key = placement_key(
                pieces, (int(action.is_hold), *action.placement), footprints
            )
            bonus.setdefault(key, offset)

    def adjust(logits, masks, descriptors):
        logits = logits.copy()
        for slot in np.flatnonzero(masks[0]):
            key = placement_key(
                pieces, tuple(map(int, descriptors[0, slot])), footprints
            )
            logits[0, slot] += bonus.get(key, 0.0)
        return logits

    return adjust


def rank_matches(position, searched, footprints, visits=None):
    """Return the native winner or its highest-ranked eligible executable keep."""
    if searched["dead"]:
        return None
    pieces = position.observation.pieces
    admitted = {}
    for candidate in position.candidates:
        if candidate.is_keep and not candidate.possibly_dies:
            descriptor = candidate.is_hold, *candidate.placement
            admitted.setdefault(
                placement_key(pieces, descriptor, footprints), candidate
            )

    eligible = np.flatnonzero(searched["cand_mask"] & searched["gate_mask"])
    ordered = sorted(
        eligible,
        key=lambda slot: (
            slot != searched["slot"],
            -searched["counts"][slot],
            -searched["pi"][slot],
            slot,
        ),
    )
    winner = None
    for slot in ordered:
        descriptor = tuple(map(int, searched["descriptors"][slot]))
        key = placement_key(pieces, descriptor, footprints)
        if key not in admitted:
            continue
        candidate = admitted[key]
        if winner is None:
            winner = candidate
            if visits is None:
                break
        count = int(searched["counts"][slot])
        if count:
            visits[candidate.keys] += count
    return winner


class PublicMCTSController(Controller):
    """Select executable moves with exact admission after determinized MCTS."""

    def __init__(
        self,
        checkpoint,
        sims,
        leaves,
        device="/CPU:0",
        *,
        cpuct=None,
        root_prior=None,
        root_prior_weight=1.0,
    ):
        self.device = device
        if not 0 <= root_prior_weight <= np.finfo(np.float32).max:
            raise ValueError("Public root prior weight must be finite and nonnegative")
        if device == "/GPU:0" and not tf.config.list_physical_devices("GPU"):
            raise RuntimeError("GPU evaluation requires an available GPU")
        super().__init__()
        self.footprints = orientation_footprints()
        self.root_prior = root_prior
        self.root_prior_weight = root_prior_weight
        self.save_search_targets = False
        self.last_visits = None
        with tf.device(self.device):
            network, config, self.return_scale = load_placement_checkpoint(
                checkpoint, sims=sims, leaves=leaves, cpuct=cpuct
            )
            self.searcher = PlacementMCTS(network, config)
            self.searcher._fullb = leaves
            self.searcher._net_eval(
                np.zeros((leaves, MODEL_ROWS, 10, 1), dtype=np.float32),
                np.ones((leaves, 7), dtype=np.int64),
                np.zeros((leaves, 3), dtype=np.float32),
                np.zeros((leaves, MCTS_CANDIDATE_CAPACITY, 18), dtype=np.float32),
                np.ones((leaves, MCTS_CANDIDATE_CAPACITY), dtype=bool),
            )

    def root_offsets(self, position):
        return public_prior_offsets(position, self.root_prior, self.root_prior_weight)

    def decide(self, observation):
        start = perf_counter()
        self.last_visits = Counter() if self.save_search_targets else None
        position = self.collect(observation)
        choice, reason = self.select_fallback(position)
        attempted = matched = False
        if reason in {"inactive", "keep"} and position.coverage_complete:
            if (
                position.observation.pending
                or not position.features.known.all()
                or not position.bag_remainders
            ):
                reason = "mcts_public_state_fallback"
            else:
                root = public_root(position, self.max_holes)
                adjust = map_root_prior(
                    position, self.footprints, self.root_offsets(position)
                )
                attempted = True
                with tf.device(self.device):
                    searched = self.searcher.search(
                        [root],
                        self.return_scale,
                        [0.0],
                        include_descriptors=True,
                        root_logit_adjuster=adjust,
                    )[0]
                candidate = rank_matches(
                    position, searched, self.footprints, self.last_visits
                )
                if candidate is None:
                    reason = "mcts_unmatched_fallback"
                else:
                    choice = candidate
                    matched = True
                    reason = f"mcts_{reason}"
        if choice is not None:
            self.commit(position, choice)
        elapsed = (perf_counter() - start) * 1000
        return Decision(
            choice,
            reason,
            elapsed,
            position.coverage_complete,
            elapsed > DEADLINE_MS,
            matched,
            attempted,
        )


def anytime_from_fixed(
    fixed,
    search_budget_ms,
    *,
    worlds=1,
    root_logit_scale=1.0,
    full_leaf_worlds=False,
    single_packet_limit=None,
    search_pending_packets=False,
    emergency_surge=False,
):
    """Keep the warmed model and replace the fixed search with a deadline worker."""
    from .public_mcts_anytime import AnytimePublicMCTSController

    if search_pending_packets and single_packet_limit != 4:
        raise ValueError("Pending-packet search requires the uniform 1–4-row law")

    searcher = fixed.searcher
    root_builder = public_root
    if full_leaf_worlds:
        if not 2 <= worlds <= 8 or searcher.cfg.leaves_per_round != 16:
            raise ValueError("Full-leaf aggregation needs 2–8 worlds with 16 leaves")

        def root_builder(position, max_holes):
            return [
                _sample_public_root(position, max_holes, seed)
                for seed in public_world_seeds(position, worlds)
            ]

    elif worlds == 2:
        config = searcher.cfg
        if (
            config.num_simulations < 0
            or config.num_simulations % 2
            or not 2 <= config.leaves_per_round <= 16
            or config.leaves_per_round % 2
        ):
            raise ValueError("Two worlds require even simulation and leaf budgets")
        searcher = PlacementMCTS(
            searcher.net,
            replace(
                config,
                num_simulations=config.num_simulations // 2,
                leaves_per_round=config.leaves_per_round // 2,
            ),
        )
        root_builder = public_roots
    elif worlds != 1:
        raise ValueError("Public MCTS supports one or two worlds")
    return AnytimePublicMCTSController(
        searcher,
        fixed.return_scale,
        root_builder,
        lambda pieces, desc: placement_key(pieces, desc, fixed.footprints),
        device=fixed.device,
        search_budget_ms=search_budget_ms,
        root_offsets=fixed.root_offsets if fixed.root_prior is not None else None,
        root_logit_scale=root_logit_scale,
        worlds=worlds,
        full_leaf_worlds=full_leaf_worlds,
        single_packet_limit=single_packet_limit,
        search_pending_packets=search_pending_packets,
        emergency_surge=emergency_surge,
    )


@contextmanager
def freeze_warm_heap():
    """Put the initialized objects in the permanent generation until teardown."""
    if gc.get_freeze_count():
        raise RuntimeError("A frozen heap already exists in this process")
    gc.collect()
    gc.freeze()
    try:
        yield gc.get_freeze_count()
    finally:
        gc.unfreeze()


@contextmanager
def open_public_mcts(
    checkpoint,
    *,
    sims=None,
    leaves=None,
    cpuct=None,
    search_budget_ms=None,
    pc_prior_bonus=None,
    single_packet_limit=None,
):
    """Open the bounded public controller with the live evaluation profile."""
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    fixed = PublicMCTSController(
        checkpoint,
        128 if sims is None else sims,
        8 if leaves is None else leaves,
        device,
        cpuct=cpuct,
    )
    fixed.searcher.cfg.total_attack_credit = True
    fixed.searcher.cfg.pc_prior_bonus = (
        0.0 if pc_prior_bonus is None else pc_prior_bonus
    )
    player = anytime_from_fixed(
        fixed,
        search_budget_ms=72.0 if search_budget_ms is None else search_budget_ms,
        single_packet_limit=single_packet_limit,
    )
    try:
        with freeze_warm_heap():
            yield player
    finally:
        player.close()
