"""Rank exact opening outcomes with a NumPy policy trained on oracle traces."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from distill_preview import CAPACITY, classes, digest
from offline_frontier import native_modules
from pc_patterns.chain_audit import PIECES, audit
from public_mcts_labels import candidate_class, canonical


FEATURE_VERSION = 1
HEIGHT_LIMIT = 4
STOCK_LIMIT = 12
HASH_SIZE = 1 << 18
MIRROR_PIECE = np.array([0, 1, 3, 2, 4, 7, 6, 5], np.uint64)
COLS = np.uint16(1) << np.arange(10, dtype=np.uint16)
HEIGHTS = 1 + np.arange(6, dtype=np.uint8)
POW8 = np.uint64(1) << (3 * np.arange(7, dtype=np.uint64))
POW10 = np.uint64(1) << (10 * np.arange(6, dtype=np.uint64))
REVERSE = np.sum(
    ((np.arange(1024, dtype=np.uint16)[:, None] & COLS) != 0) * COLS[::-1],
    axis=1,
    dtype=np.uint16,
)
COUNT = np.sum(
    (np.arange(1024, dtype=np.uint16)[:, None] & COLS) != 0, axis=1, dtype=np.uint8
)


def in_support(board):
    board = np.asarray(board)
    return len(board) == 40 and (
        not np.any(board[:-HEIGHT_LIMIT])
        and int(COUNT[board[-HEIGHT_LIMIT:]].sum()) <= STOCK_LIMIT
    )


def hashed(group, shape, context=0):
    context = np.asarray(context, np.uint64)
    z = np.asarray(shape, np.uint64) ^ (context * np.uint64(0x9E3779B97F4A7C15))
    z ^= np.uint64((group * 0x517CC1B727220A95) & ((1 << 64) - 1))
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> 31)) & (HASH_SIZE - 1)).astype(np.int32)


def features(board, public, bank, combo, batch, slots):
    original = batch.boards[slots, -6:][:, ::-1]
    reversed_rows = REVERSE[original]
    plain = original @ POW10
    reverse = reversed_rows @ POW10
    raw_queue = np.maximum(batch.next_pieces[slots], 0)
    mirrored_queue = MIRROR_PIECE[raw_queue]
    mirror = (reverse < plain) | (
        (reverse == plain) & (mirrored_queue @ POW8 < raw_queue @ POW8)
    )
    rows = np.where(mirror[:, None], reversed_rows, original)
    shape = np.minimum(reverse, plain)
    queue = np.where(mirror[:, None], mirrored_queue, raw_queue).astype(np.uint64)
    active, hold, next_one, next_two = queue[:, :4].T
    future = queue[:, [0, 2, 3, 4, 5, 6]]
    supply = np.bitwise_or.reduce(np.uint64(1) << future[:, :3], axis=1)

    was = np.asarray(board[-6:][::-1], np.uint16)
    parent = np.where(mirror[:, None], REVERSE[was], was)
    parent_shape = parent @ POW10
    root_piece = np.where(mirror, MIRROR_PIECE[public[0]], np.uint64(public[0]))
    root_hold = np.where(mirror, MIRROR_PIECE[public[1]], np.uint64(public[1]))
    swapped = batch.moves[slots, 0].astype(bool)
    placed = np.where(swapped, np.where(root_hold, root_hold, active), root_piece)
    # An empty hold consumes the first preview and leaves the second as active.
    first_preview = np.where(mirror, MIRROR_PIECE[public[2]], np.uint64(public[2]))
    placed = np.where(swapped & (root_hold == 0), first_preview, placed)

    filled = (rows[:, :, None] & COLS[None, None, :]) != 0
    height = np.max(filled * HEIGHTS[None, :, None], axis=1)
    col_count = filled.sum(axis=1)
    holes = height - col_count
    bump = np.abs(np.diff(height.astype(np.float32), axis=1))
    counts = COUNT[rows]
    extent = col_count != 0
    left = np.argmax(extent, axis=1).astype(np.uint64)
    right = np.argmax(extent[:, ::-1], axis=1).astype(np.uint64)
    width = np.where(extent.any(axis=1), 10 - left - right, 0)
    profile = height.astype(np.uint64) @ (
        np.uint64(1) << (np.arange(10, dtype=np.uint64) * 3)
    )
    relative = (rows >> left[:, None]) @ POW10
    relative = np.minimum(relative, (REVERSE[rows] >> right[:, None]) @ POW10)
    stock = counts.sum(axis=1).astype(np.uint64)
    cells = int(COUNT[was].sum())
    effects = batch.effects[slots]
    max_height = height.max(axis=1)
    # The parent and child are oriented together.
    diff = (rows ^ parent) @ POW10

    ids = np.column_stack(
        [
            hashed(1, shape),
            hashed(2, shape, active),
            hashed(3, shape, hold),
            hashed(4, shape, active + 8 * hold),
            hashed(5, shape, active + 8 * hold + 64 * next_one),
            hashed(6, shape, supply),
            hashed(7, shape, placed),
            hashed(8, shape, parent_shape),
            hashed(9, relative, active + 8 * hold),
            hashed(10, relative, left + 10 * right + 100 * placed),
            hashed(11, profile, active + 8 * hold),
            hashed(12, rows[:, :2] @ POW10[:2], stock + 40 * active),
            hashed(13, diff, placed + 8 * np.uint64(cells)),
            hashed(14, relative, active + 8 * next_one + 64 * next_two),
            hashed(15, plain, raw_queue[:, 0].astype(np.uint64)),
            hashed(16, relative, stock + 40 * root_piece + 320 * placed),
        ]
    )
    geometry = np.column_stack(
        [
            height,
            holes,
            bump,
            counts,
            height.max(axis=1),
            holes.sum(axis=1),
            bump.sum(axis=1),
            extent.sum(axis=1),
            width,
            (left == 0).astype(np.float32),
            (right == 0).astype(np.float32),
            np.sum(filled[:, 0, 1:] != filled[:, 0, :-1], axis=1),
            counts.max(axis=1),
            counts.max(axis=1) - counts[:, 0].astype(np.int32),
            np.sum(filled[:, :4, 1:] != filled[:, :4, :-1], axis=(1, 2)),
            effects[:, 2:4],
            effects[:, 0] > bank,
            effects[:, 1] > combo,
            effects[:, 0] >= 4,
            swapped,
            batch.board_cost[slots],
        ]
    ).astype(np.float32)
    distinct = np.eye(8, dtype=np.float32)[queue[:, :4]]
    piece_cross = np.concatenate(
        [
            distinct[:, 0] * max_height[:, None],
            distinct[:, 1] * max_height[:, None],
            distinct[:, 0] * holes.sum(axis=1)[:, None],
            distinct[:, 1] * width[:, None],
        ],
        axis=1,
    )
    dense = np.ascontiguousarray(np.column_stack([geometry, piece_cross]), np.float32)
    return ids, dense


def public_afterstates(position):
    """Pack the controller's admitted low-board outcomes in candidate order."""
    observation = position.observation
    if observation.pending or not position.features.known.all():
        return None
    board = (position.features.board * COLS).sum(axis=1, dtype=np.uint16)
    if not in_support(board):
        return None
    slots = [
        i
        for i, action in enumerate(position.candidates)
        if action.is_keep and not action.possibly_dies
    ]
    if not slots:
        return None
    actions = [position.candidates[i] for i in slots]
    states = [action.after for action in actions]
    occupancy = np.stack([state.board for state in states])
    scalar = np.stack([state.scalars for state in states])
    batch = SimpleNamespace(
        boards=(occupancy * COLS).sum(axis=2, dtype=np.uint16),
        next_pieces=np.stack([state.pieces for state in states]),
        effects=scalar[:, [0, 1, 5, 7, 9]].astype(np.int32),
        moves=np.asarray([action.is_hold for action in actions])[:, None],
        board_cost=np.asarray([action.board_cost for action in actions], np.float32),
    )
    return board, batch, slots


@dataclass(frozen=True)
class AfterstatePrior:
    categorical: np.ndarray
    dense: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coefficient: float

    @classmethod
    def from_file(cls, file):
        with np.load(file, allow_pickle=False) as source:
            if int(source["version"]) != FEATURE_VERSION:
                raise ValueError("Unsupported afterstate prior version")
            return cls(
                source["categorical"],
                source["dense"],
                source["center"],
                source["scale"],
                float(source["coefficient"]),
            )

    def logits(self, ids, dense):
        return (
            self.coefficient * self.categorical[ids].sum(axis=-1)
            + ((dense - self.center) * self.scale) @ self.dense
        )

    def score(self, board, public, bank, combo, batch):
        """Return root logits for exact eligible slots, or abstain outside support."""
        if not in_support(board):
            return None
        if len(batch.offsets) != 2:
            raise ValueError("Expected one root's native rollout candidates")
        admitted = (batch.effects[:, 4] == 0) & (batch.effects[:, 0] >= bank)
        slots = np.flatnonzero(admitted)
        if not len(slots):
            return None
        ids, geometric = features(board, public, bank, combo, batch, slots)
        scores = np.full(len(batch.moves), -np.inf, np.float32)
        scores[slots] = self.logits(ids, geometric)
        return scores

    def position_scores(self, position, packed):
        board, batch, slots = packed
        observation = position.observation
        sparse, dense = features(
            board,
            observation.pieces,
            observation.b2b,
            observation.combo,
            batch,
            np.arange(len(slots)),
        )
        scores = np.full(len(position.candidates), -np.inf, np.float32)
        scores[slots] = self.logits(sparse, dense)
        return scores

    def __call__(self, position):
        """Score already enumerated outcomes from a public controller position."""
        packed = public_afterstates(position)
        return None if packed is None else self.position_scores(position, packed)


def collect(path, counts, engine):
    for game in map(json.loads, path.read_text().splitlines()):
        if "segments" not in game:
            continue
        audit(game)
        raw = np.array([PIECES.index(x) for x in game["raw"]], np.int32)
        board, bank, combo, draw, hold = np.zeros(40, np.uint16), -1, -1, 0, 0
        for segment in game["segments"]:
            for phase, step in enumerate(segment["steps"]):
                public = [int(raw[draw]), hold, *raw[draw + 1 : draw + 6]]
                keys = canonical(step["keys"])
                swapped = keys[0] == 1
                draw += 1 + int(swapped and not hold)
                if swapped:
                    hold = public[0]
                if in_support(board):
                    candidate = engine.enumerate([board], [public], [bank], [combo])
                    if len(candidate.moves) > CAPACITY:
                        raise ValueError("Unexpected native candidate count")
                    ids, reps = classes(candidate, bank)
                    selected, method = candidate_class(
                        candidate,
                        ids,
                        {canonical(k): i for i, k in enumerate(candidate.keys)},
                        keys,
                        step["effect"],
                        step["after"],
                        hold,
                        [raw[draw], hold, *raw[draw + 1 : draw + 6]],
                    )
                    if selected < 0:
                        raise ValueError(
                            f"Unmapped teacher lock in seed {game['seed']}"
                        )
                    counts[method] += 1
                    sparse, dense = features(
                        board, public, bank, combo, candidate, reps
                    )
                    native = candidate.board_cost[reps]
                    yield game["seed"], phase, sparse, dense, native, selected
                else:
                    counts["abstained_early" if phase < 4 else "abstained_late"] += 1
                board = np.asarray(step["after"], np.uint16)
                bank, combo = step["effect"][:2]


def pack(examples):
    seeds, phases, sparse, geometric, native, truth = zip(*examples, strict=True)
    dims = max(map(len, sparse))
    size = len(seeds)
    ids = np.zeros((size, dims, sparse[0].shape[-1]), np.int32)
    dense = np.zeros((size, dims, geometric[0].shape[-1]), np.float32)
    cost = np.full((size, dims), np.inf, np.float32)
    for i, (a, b, c) in enumerate(zip(sparse, geometric, native, strict=True)):
        ids[i, : len(a)] = a
        dense[i, : len(b)] = b
        cost[i, : len(c)] = c
    return np.asarray(seeds), np.asarray(phases), ids, dense, cost, np.asarray(truth)


def fit(ids, dense, truth, mask, training, epochs, seed, rate, coefficient):
    rng = np.random.default_rng(seed)
    features_valid = dense[training][mask[training]]
    center = features_valid.mean(axis=0)
    scale = np.maximum(features_valid.std(axis=0), 0.5) ** -1
    standard = np.ascontiguousarray((dense - center) * scale, np.float32)
    sparse_w = np.zeros(HASH_SIZE, np.float32)
    dense_w = np.zeros(dense.shape[-1], np.float32)
    sparse_sq = np.full_like(sparse_w, 0.01)
    dense_sq = np.full_like(dense_w, 0.01)
    for _ in range(epochs):
        order = rng.permutation(training)
        for start in range(0, len(order), 48):
            rows = order[start : start + 48]
            indices = ids[rows]
            geometry = standard[rows]
            logits = coefficient * sparse_w[indices].sum(axis=-1) + geometry @ dense_w
            logits[~mask[rows]] = -np.inf
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(rows)), truth[rows]] -= 1
            probs /= len(rows)
            valid = mask[rows]
            columns = indices[valid].ravel()
            weights = np.repeat(probs[valid], ids.shape[-1])
            sparse_g = np.bincount(
                columns, coefficient * weights, minlength=len(sparse_w)
            ).astype(np.float32)
            dense_g = probs.ravel() @ geometry.reshape(-1, geometry.shape[-1])
            dense_g += 0.005 * dense_w
            sparse_sq += sparse_g * sparse_g
            dense_sq += dense_g * dense_g
            sparse_w -= rate * sparse_g / np.sqrt(sparse_sq)
            dense_w -= rate * dense_g / np.sqrt(dense_sq)
        sparse_w *= 0.96
    return AfterstatePrior(sparse_w, dense_w, center, scale, coefficient)


def ranks(scores, target):
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = 1 + np.argmax(order == target[:, None], axis=1)
    return {
        "count": len(target),
        "top1": float(np.mean(ranked == 1)),
        "top3": float(np.mean(ranked <= 3)),
        "top5": float(np.mean(ranked <= 5)),
        "mrr": float(np.mean(1 / ranked)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rate", type=float, default=0.065)
    parser.add_argument("--coefficient", type=float, default=0.5)
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.suffix != ".npz" or args.output.exists() or report_path.exists():
        parser.error("Choose a new NPZ path and sidecar")
    started = perf_counter()
    engine = native_modules()[0]()
    counts = Counter()
    examples = list(collect(args.source, counts, engine))
    seeds, phases, ids, dense, native, target = pack(examples)
    training = np.flatnonzero(seeds % 4 != 0)
    validation = np.flatnonzero(seeds % 4 == 0)
    mask = np.isfinite(native)
    collected = perf_counter()
    model = fit(
        ids,
        dense,
        target,
        mask,
        training,
        args.epochs,
        361200,
        args.rate,
        args.coefficient,
    )
    trained = perf_counter()
    logits = model.logits(ids, dense)
    logits[~mask] = -np.inf
    split = {
        "train": training,
        "validation": validation,
        "early_validation": validation[phases[validation] < 4],
        "each_phase": {i: validation[phases[validation] == i] for i in range(4)},
    }
    metrics = {
        name: dict(
            model=ranks(logits[idx], target[idx]),
            geometry=ranks(-native[idx], target[idx]),
        )
        for name, idx in split.items()
        if name != "each_phase"
    }
    metrics["each_phase"] = {
        i: ranks(logits[idx], target[idx]) for i, idx in split["each_phase"].items()
    }
    np.savez_compressed(
        args.output,
        version=FEATURE_VERSION,
        categorical=model.categorical,
        dense=model.dense,
        center=model.center,
        scale=model.scale,
        coefficient=model.coefficient,
    )
    with report_path.open("x") as report:
        payload = dict(
            source_sha256=digest(args.source),
            artifact_sha256=digest(args.output),
            folds="Validation seeds modulo 4 equal zero",
            train_seeds=np.unique(seeds[training]).tolist(),
            validation_seeds=np.unique(seeds[validation]).tolist(),
            support=dict(height=HEIGHT_LIMIT, stock=STOCK_LIMIT),
            mapped=counts,
            settings=dict(
                epochs=args.epochs,
                rate=args.rate,
                categorical_coefficient=args.coefficient,
            ),
            collect_seconds=collected - started,
            fit_seconds=trained - collected,
            metrics=metrics,
        )
        json.dump(payload, report, indent=2, allow_nan=False)
    print(json.dumps(payload, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
