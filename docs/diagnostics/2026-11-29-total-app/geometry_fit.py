"""Fit a regularized geometry residual on matched action returns."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from fit_pairs import INPUTS, read_pairs, split_groups
from qtris.survival.geometry_residual import FEATURES, board_height, geometry_features

_COLS = np.arange(10)


def occupancy(boards):
    return ((boards[..., None] >> _COLS) & 1).astype(bool)


def features(worlds, batch, width):
    """Build dense features and exact admission masks for scored placements."""
    counts = np.diff(batch.offsets)
    rows = np.repeat(np.arange(len(worlds)), counts)
    slots = np.arange(len(rows)) - batch.offsets[rows]
    included = slots < width
    rows, slots = rows[included], slots[included]
    dense = np.zeros((len(worlds), width, len(FEATURES)), dtype=np.float32)
    admitted = np.zeros((len(worlds), width), dtype=bool)
    if not len(rows):
        return dense, admitted

    after_bank, _, clears, attack, died = batch.effects[included].T
    bank = np.array([w.bank for w in worlds], dtype=np.int64)[rows]
    root_heights = board_height(occupancy(np.stack([w.board for w in worlds])))
    dense[rows, slots] = geometry_features(
        root_heights[rows],
        occupancy(batch.boards[included]),
        batch.board_cost[included],
        bank,
        np.asarray([w.combo for w in worlds], dtype=np.int64)[rows],
        after_bank,
        clears,
        attack,
        batch.next_pieces[included],
    )
    admitted[rows, slots] = (died == 0) & (after_bank >= bank)
    return dense, admitted


@dataclass(frozen=True)
class GeometryRanker:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    metadata: dict

    @classmethod
    def from_file(cls, path):
        """Restore the feature normalization and fitted residual coefficients."""
        with np.load(path, allow_pickle=False) as artifact:
            if tuple(artifact["features"].tolist()) != FEATURES:
                raise ValueError("Unrecognized geometry feature contract")
            center, scale, weights = (
                artifact[name] for name in ("center", "scale", "weights")
            )
            metadata = json.loads(artifact["metadata"].item())
        if any(
            a.shape != (len(FEATURES),) or not np.isfinite(a).all()
            for a in (center, scale, weights)
        ) or np.any(scale <= 0):
            raise ValueError("Invalid geometry coefficients or normalization")
        return cls(center, scale, weights, metadata)

    def transform(self, raw):
        return np.clip((raw - self.center) / self.scale, -5, 5)

    def score(self, worlds, batch, logits):
        """Add the residual while leaving candidate admission to the rollout policy."""
        raw, _ = features(worlds, batch, logits.shape[1])
        residual = self.transform(raw) @ self.weights
        if self.metadata.get("active_only"):
            residual *= np.asarray([w.bank >= 0 for w in worlds])[:, None]
        return logits + residual


def source_data(pairs, audited, player, branches):
    """Recreate the paired candidate batches from saved public observations."""
    count, width = pairs["mask"].shape
    roots = [row for row in audited["roots"] if "pair" in row]
    if len(roots) != count:
        raise ValueError("Audit and NPZ cover different pairs")
    worlds, survival_win = [], np.zeros(count)
    for i, root in enumerate(roots):
        pair, candidates = root["pair"], root["candidates"]
        win, lose = (candidates[pair[name]] for name in ("winner", "loser"))
        state = pairs["state"][i]
        visible = pairs["board"][i, ..., 0]
        if (
            int(root["seed"]) != pairs["group"][i]
            or (root["bank"], root["combo"], 0) != tuple(state)
            or root["occupied"] != np.count_nonzero(visible)
            or win["slot"] != pairs["winner"][i]
            or lose["slot"] != pairs["loser"][i]
            or not np.isclose(pair["weight"], pairs["weight"][i])
        ):
            raise ValueError(f"Audit and public pair {i} disagree")
        board = np.zeros(40, dtype=np.uint16)
        board[-24:] = ((visible != 0) * (1 << _COLS)).sum(axis=1)
        worlds.append(
            branches.World(
                board,
                pairs["pieces"][i],
                int(state[0]),
                int(state[1]),
                np.zeros(0, dtype=np.int64),
            )
        )
        survival_win[i] = np.mean(
            [
                a["alive"] and not b["alive"]
                for a, b in zip(win["outcomes"], lose["outcomes"], strict=True)
            ]
        )
    batch = player.engine.enumerate(
        [w.board for w in worlds],
        [w.pieces for w in worlds],
        [w.bank for w in worlds],
        [w.combo for w in worlds],
    )
    inputs = branches.visible_inputs(worlds, batch)
    for field, values in zip(INPUTS, inputs, strict=True):
        if not np.array_equal(pairs[field], values):
            raise ValueError(f"Native reconstruction differs from saved {field}")
    raw, valid = features(worlds, batch, width)
    rows = np.arange(count)
    if not np.all(valid[rows, pairs["winner"]] & valid[rows, pairs["loser"]]):
        raise ValueError("Training pair contains an inadmissible action")
    logits = np.concatenate(
        [
            player.logits(tuple(values[start : start + 32] for values in inputs))
            for start in range(0, count, 32)
        ]
    ).astype(np.float64)
    if not np.isfinite(logits[valid]).all():
        raise ValueError("Checkpoint returned nonfinite logits")
    return raw, valid, logits, survival_win


def log_policy(logits, valid):
    masked = np.where(valid, logits, -1e9)
    return masked - np.logaddexp.reduce(masked, axis=1, keepdims=True)


def fit(raw, valid, prior, winners, losers, row_weights, train, kl_weight, ridge):
    selected = raw[train][valid[train]].astype(np.float64)
    center = selected.mean(axis=0)
    scale = np.maximum(selected.std(axis=0), 0.25)
    initial = np.zeros(len(FEATURES))
    ranker = GeometryRanker(center, scale, initial, {})
    x = ranker.transform(raw[train])
    old = prior[train]
    valid = valid[train]
    sample = np.arange(len(train))
    winners, losers = winners[train], losers[train]
    dx = x[sample, winners] - x[sample, losers]
    margin_old = old[sample, winners] - old[sample, losers]
    mass = row_weights[train] / row_weights[train].sum()
    old_logp = log_policy(old, valid)
    old_p = np.exp(old_logp)

    def evaluate(weights):
        margin = margin_old + dx @ weights
        logp = log_policy(old + x @ weights, valid)
        kl = (old_p * (old_logp - logp)).sum(axis=1).mean()
        value = (
            mass @ np.logaddexp(0, -margin)
            + kl_weight * kl
            + ridge / 2 * (weights @ weights)
        )
        return value, margin, np.exp(logp)

    weights = initial
    ridge_matrix = ridge * np.eye(len(FEATURES))
    for iteration in range(50):
        value, margin, prob = evaluate(weights)
        error = np.exp(-np.logaddexp(0, margin))
        gradient = (
            -(mass * error) @ dx
            + kl_weight * np.einsum("bi,bik->k", prob - old_p, x) / len(train)
            + ridge * weights
        )
        if np.max(np.abs(gradient)) < 1e-7:
            return GeometryRanker(center, scale, weights, {}), iteration
        curvature = mass * error * (1 - error)
        expected = np.einsum("bi,bik->bk", prob, x)
        covariance = np.einsum("bi,bij,bik->jk", prob, x, x) - expected.T @ expected
        hessian = (
            dx.T @ (dx * curvature[:, None])
            + kl_weight * covariance / len(train)
            + ridge_matrix
        )
        direction = np.linalg.solve(hessian, gradient)
        for trial in range(16):
            step = 0.5**trial
            update = weights - step * direction
            if evaluate(update)[0] <= value - 1e-4 * step * (gradient @ direction):
                weights = update
                break
        else:
            raise RuntimeError("Geometry fit could not reduce the objective")
    raise RuntimeError("Geometry fit did not converge")


def metrics(rows, pairs, old, new, mask, survival_win):
    winner, loser = pairs["winner"][rows], pairs["loser"][rows]
    weight = pairs["weight"][rows]
    old_logp, new_logp = (log_policy(logits[rows], mask[rows]) for logits in (old, new))
    before, after = (
        logp[np.arange(len(rows)), winner] - logp[np.arange(len(rows)), loser]
        for logp in (old_logp, new_logp)
    )

    def pair_stats(margin, use):
        if not weight[use].any():
            return None
        return dict(
            accuracy=float(
                np.average(
                    (margin[use] > 0) + 0.5 * (margin[use] == 0), weights=weight[use]
                )
            ),
            loss=float(np.average(np.logaddexp(0, -margin[use]), weights=weight[use])),
        )

    all_rows, survival_rows = slice(None), survival_win[rows] > 0
    return dict(
        pairs=len(rows),
        survival_pairs=int(survival_rows.sum()),
        before=pair_stats(before, all_rows),
        after=pair_stats(after, all_rows),
        survival_before=pair_stats(before, survival_rows),
        survival_after=pair_stats(after, survival_rows),
        mean_kl=float((np.exp(old_logp) * (old_logp - new_logp)).sum(axis=1).mean()),
        changed_top_rate=float((old_logp.argmax(1) != new_logp.argmax(1)).mean()),
    )


def checkpoint_files(prefix):
    parent = Path(prefix).parent
    name = Path(prefix).name
    paths = (parent / f"{name}.index", *sorted(parent.glob(f"{name}.data-*")))
    hashes = {}
    for path in paths:
        with path.open("rb") as source:
            hashes[path.name] = file_digest(source, "sha256").hexdigest()
    return hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/1v1_placement_az/ckpt-1325"),
    )
    p.add_argument("--holdout-group", type=int, action="append")
    p.add_argument("--seed", type=int, default=31000)
    p.add_argument("--ridge", type=float, default=0.15)
    p.add_argument("--kl-weight", type=float, default=2.0)
    p.add_argument("--survival-boost", type=float, default=1.0)
    args = p.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        p.error("output must be a fresh .npz file")
    if (
        not np.isfinite([args.ridge, args.kl_weight, args.survival_boost]).all()
        or min(args.ridge, args.kl_weight) <= 0
        or args.survival_boost < 0
        or args.seed < 0
    ):
        p.error("ridge and KL must be positive, survival boost and seed nonnegative")

    import branches
    from qtris.training.attack_risk import resolve_checkpoint

    audit_path = args.audit or args.pairs.with_suffix(".json")
    pairs = read_pairs(args.pairs)
    audit = json.loads(audit_path.read_text())
    checkpoint = resolve_checkpoint(args.checkpoint.resolve())
    if resolve_checkpoint(Path(audit["config"]["checkpoint"]).resolve()) != checkpoint:
        raise ValueError("Audit continuation and source checkpoint disagree")
    groups = pairs["group"]
    train, held_out = split_groups(
        groups, pairs["weight"], args.holdout_group, np.random.default_rng(args.seed)
    )
    player = branches.Rollouts(checkpoint)
    raw, valid, prior, survival_win = source_data(pairs, audit, player, branches)
    row_weights = pairs["weight"] * (1 + args.survival_boost * survival_win)
    ranker, iterations = fit(
        raw,
        valid,
        prior,
        pairs["winner"],
        pairs["loser"],
        row_weights,
        train,
        args.kl_weight,
        args.ridge,
    )
    fitted = prior + ranker.transform(raw) @ ranker.weights
    report = dict(
        source_checkpoint=checkpoint,
        checkpoint_files_sha256=checkpoint_files(checkpoint),
        pairs_sha256=sha256(args.pairs.read_bytes()).hexdigest(),
        audit_sha256=sha256(audit_path.read_bytes()).hexdigest(),
        group_seed=args.seed,
        train_groups=np.unique(groups[train]).tolist(),
        held_out_groups=np.unique(groups[held_out]).tolist(),
        ridge=args.ridge,
        kl_weight=args.kl_weight,
        survival_boost=args.survival_boost,
        optimizer_iterations=iterations,
        coefficients=dict(zip(FEATURES, ranker.weights.tolist())),
        train=metrics(train, pairs, prior, fitted, valid, survival_win),
        held_out=metrics(held_out, pairs, prior, fitted, valid, survival_win),
        groups={
            int(g): metrics(
                np.flatnonzero(groups == g), pairs, prior, fitted, valid, survival_win
            )
            for g in np.unique(groups)
        },
    )
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            features=FEATURES,
            center=ranker.center,
            scale=ranker.scale,
            weights=ranker.weights,
            metadata=json.dumps(report, allow_nan=False),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
