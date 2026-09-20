"""Placement feature contract for the candidate-ranking (placement) model.

Each candidate move is an 18-dim placement descriptor (fusion-style: the piece
and where it locks, no resulting board / lines / attack). Candidates are packed
into a fixed 128-slot tensor: slots 0:64 are no-hold placements, 64:128 are hold
placements; within each branch the top-64 by search score are kept and the rest
are SENTINEL-scored (masked at train time). This module is the single source of
truth shared by datagen and the runtime/demo candidate builder.
"""

import json
from pathlib import Path

import numpy as np

PLACEMENT_FEATURE_DIM = 18
MODEL_ROWS = 24  # model-visible board height (net input is (MODEL_ROWS, 10, 1))
# Dense-path packing (BC dataset + pretrain): top-K per hold/no-hold branch.
BRANCH_CAPACITY = 64
CANDIDATE_CAPACITY = 2 * BRANCH_CAPACITY  # 128
# Placement MCTS slot capacity; keep in sync with C MCAP in b2b_search.c (handshake in cmcts).
# The multi-landing enum packs up to MCTS_BRANCH_CAPACITY placements per hold/no-hold branch.
MCTS_BRANCH_CAPACITY = 64
MCTS_CANDIDATE_CAPACITY = 2 * MCTS_BRANCH_CAPACITY  # 128
SENTINEL = np.float32(-1e30)  # score for empty/masked slots
PAD = 11  # key-sequence padding token

# 18-dim layout: piece onehot[0:7] | rot onehot[7:11] | col[11] | row[12]
#                | spin onehot[13:17] | hold[17]


SCORE_CONTRACT = "final_frontier_v1"
MANIFEST = "oracle_scores.json"


def require_oracle_contract(dataset_path):
    """Require labels scored at the teacher's final search frontier."""
    path = Path(dataset_path) / MANIFEST
    try:
        data = json.loads(path.read_text())
        contract = data.get("score_contract") if isinstance(data, dict) else None
    except (OSError, ValueError):
        contract = None
    if contract != SCORE_CONTRACT:
        raise ValueError(
            f"{dataset_path} has unversioned or incompatible oracle scores. "
            "Regenerate or relabel into a new dataset before pretraining or appending; "
            "mixed-depth scores can contradict the teacher's chosen setup moves."
        )


def write_oracle_contract(dataset_path):
    """Record the oracle score contract alongside a saved dataset."""
    (Path(dataset_path) / MANIFEST).write_text(
        json.dumps({"score_contract": SCORE_CONTRACT}, indent=2) + "\n"
    )


def encode_placement_features(
    piece_value, rot, norm_col, landing_row, spin_type, is_hold, row_norm
):
    """One placement descriptor. `piece_value` is the C enum (1..7, I,J,L,O,S,T,Z)."""
    f = np.zeros(PLACEMENT_FEATURE_DIM, dtype=np.float32)
    if 1 <= piece_value <= 7:
        f[piece_value - 1] = 1.0
    f[7 + rot] = 1.0
    f[11] = norm_col / 9.0
    # landing row relative to the visible window (matches the 24-row training board)
    window_row = landing_row - (row_norm + 1 - MODEL_ROWS)
    f[12] = min(max(window_row / (MODEL_ROWS - 1), 0.0), 1.0) if row_norm > 0 else 0.0
    f[13 + spin_type] = 1.0
    f[17] = float(is_hold)
    return f


def _branch_order(actions, cand_scores):
    """(slot, candidate_index) pairs: top-64 of each branch (no-hold, hold) by score."""
    is_hold = actions // 160
    pairs = []
    for branch in (0, 1):
        sel = np.flatnonzero(is_hold == branch)
        if sel.size == 0:
            continue
        order = sel[np.argsort(cand_scores[sel])[::-1]][:BRANCH_CAPACITY]
        base = branch * BRANCH_CAPACITY
        pairs.extend((base + rank, int(ci)) for rank, ci in enumerate(order))
    return pairs


def _decode_vec(action, landing_row, active_piece, hold_piece, queue0, row_norm):
    """Decode one dense action index + landing row into its placement vector."""
    is_hold = int(action // 160)
    rem = int(action % 160)
    rot, norm_col, spin = rem // 40, (rem % 40) // 4, rem % 4
    piece = (
        active_piece if is_hold == 0 else (hold_piece if hold_piece != 0 else queue0)
    )
    return encode_placement_features(
        piece, rot, norm_col, int(landing_row), spin, is_hold, row_norm
    )


def build_placement_target(
    cand_actions, cand_scores, cand_rows, active_piece, hold_piece, queue0, row_norm
):
    """Pack per-root search candidates into the 128-slot training target.

    Returns (placements[128,18] f32, scores[128] f32). `cand_actions` are the
    dense action indices (is_hold*160 + rot*40 + norm_col*4 + spin)."""
    placements = np.zeros((CANDIDATE_CAPACITY, PLACEMENT_FEATURE_DIM), dtype=np.float32)
    scores = np.full(CANDIDATE_CAPACITY, SENTINEL, dtype=np.float32)

    actions = np.asarray(cand_actions, dtype=np.int64)
    cand_scores = np.asarray(cand_scores, dtype=np.float32)
    for slot, ci in _branch_order(actions, cand_scores):
        placements[slot] = _decode_vec(
            actions[ci], cand_rows[ci], active_piece, hold_piece, queue0, row_norm
        )
        scores[slot] = cand_scores[ci]
    return placements, scores


def build_placement_inference(
    cand_actions,
    cand_scores,
    cand_rows,
    cand_seqs,
    active_piece,
    hold_piece,
    queue0,
    row_norm,
    max_len,
):
    """Pack candidates for play: placements + bool mask + key sequences (same slot
    order as build_placement_target). The chosen slot's sequence executes the move."""
    placements = np.zeros((CANDIDATE_CAPACITY, PLACEMENT_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros(CANDIDATE_CAPACITY, dtype=bool)
    sequences = np.full((CANDIDATE_CAPACITY, max_len), PAD, dtype=np.int64)

    actions = np.asarray(cand_actions, dtype=np.int64)
    cand_scores = np.asarray(cand_scores, dtype=np.float32)
    cand_seqs = np.asarray(cand_seqs, dtype=np.int64)
    for slot, ci in _branch_order(actions, cand_scores):
        placements[slot] = _decode_vec(
            actions[ci], cand_rows[ci], active_piece, hold_piece, queue0, row_norm
        )
        sequences[slot] = cand_seqs[ci]
        mask[slot] = True
    return placements, mask, sequences
