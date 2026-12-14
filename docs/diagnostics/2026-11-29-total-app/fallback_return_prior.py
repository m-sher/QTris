"""Estimate short returns to empty from boards reached by public fallback play."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def geometry(boards):
    b = np.asarray(boards) != 0
    n, h, _ = b.shape
    row = b.sum(2)
    columns = b.sum(1)
    heights = (b * np.arange(h, 0, -1)[None, :, None]).max(axis=1)
    holes = heights - columns
    step = np.diff(heights, axis=1)
    above = np.maximum.accumulate(b, axis=1)
    covered = above & ~b
    parity = np.indices((h, 10)).sum(0) % 2
    features = [
        b.sum((1, 2)),
        heights.max(1),
        np.ptp(heights, axis=1),
        holes.sum(1),
        holes.max(1),
        (holes > 0).sum(1),
        np.abs(step).sum(1),
        np.abs(step).max(1),
        (np.abs(step) >= 3).sum(1),
        np.abs(((2 * parity - 1) * b).sum((1, 2))),
        np.abs(columns[:, ::2].sum(1) - columns[:, 1::2].sum(1)),
        (covered[:, 1:] & b[:, :-1]).sum((1, 2)),
        (b[:, -4:, 1:] != b[:, -4:, :-1]).sum((1, 2)),
    ]
    for r in range(1, 5):
        layer = b[:, -r, :]
        features.extend(
            [
                row[:, -r],
                ((layer[:, :-1] != layer[:, 1:]).sum(1)),
                np.abs(layer[:, :5].sum(1) - layer[:, 5:].sum(1)),
            ]
        )
    for horizon in range(1, 7):
        missing = b.sum((1, 2)) + 4 * horizon
        features.append((missing % 10 == 0) & (missing // 10 >= heights.max(1)))
    return np.asarray(features, dtype=float).reshape(-1, n).T


def dataset(paths, horizon):
    boards, hits, games = [], [], set()
    for path in paths:
        data = json.loads(path.read_bytes())
        for g in data["episodes"]:
            seed = g["seed"]
            if seed in games or g["censored"] or g["own_death"] or g["breaks"]:
                raise ValueError("Expected disjoint, complete and preserving games")
            games.add(seed)
            trail = g["trajectory"]
            for i, step in enumerate(trail[:-horizon]):
                if (
                    step["decision_reason"] != "anytime_mcts"
                    or step["effect"][0] < 4
                    or not any(step["board"])
                ):
                    continue
                boards.append(step["board"])
                hits.append(
                    any(
                        not any(future["board"])
                        for future in trail[i + 1 : i + 1 + horizon]
                    )
                )
    words = np.array(boards, dtype=np.uint16)
    features = geometry((words[:, :, None] >> np.arange(10)) & 1)
    return features, np.array(hits, dtype=float), games


def design(feat, means, scales):
    base = np.clip((feat - means) / scales, -5, 5)
    return np.column_stack(
        (
            np.ones(len(feat)),
            base,
            np.maximum(0, base - 0.5),
            np.maximum(0, -base - 0.5),
        )
    )


def fit(x, y):
    w = np.zeros(x.shape[1])
    penalty = 12 * np.eye(len(w))
    penalty[0, 0] = 0
    for _ in range(25):
        prob = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        hess = (x.T * (prob * (1 - prob))) @ x
        change = np.linalg.solve(hess + penalty, x.T @ (y - prob) - penalty @ w)
        w += change
        if np.abs(change).max() < 1e-6:
            break
    return w


class ReturnPrior:
    def __init__(self, artifact):
        self.mean, self.scale, self.weight = [
            np.asarray(artifact[k]) for k in ("mean", "scale", "weights")
        ]

    def __call__(self, position):
        if (
            position.observation.b2b < 4
            or position.observation.pending
            or not position.features.known.all()
        ):
            return None
        actions = position.candidates
        if not actions:
            return None
        x = geometry(np.stack([a.after.board for a in actions]))
        scores = np.clip(design(x, self.mean, self.scale) @ self.weight, -5, 3)
        valid = np.array([a.is_keep and not a.possibly_dies for a in actions])
        output = np.full(len(scores), np.nan)
        for stock in np.unique(x[valid, 0]):
            match = valid & (x[:, 0] == stock)
            output[match] = scores[match] - scores[match].mean()
        return output


def evaluate(pred, y, stock):
    loss = np.mean(np.logaddexp(0, pred) - y * pred)
    favorable = count = 0
    for level in np.unique(stock):
        group = stock == level
        p, q = pred[group & (y == 1)], pred[group & (y == 0)]
        count += len(p) * len(q)
        favorable += (p[:, None] > q).sum() + 0.5 * (p[:, None] == q).sum()
    return dict(
        rows=len(y),
        positives=int(y.sum()),
        log_loss=float(loss),
        equal_stock_auc=float(favorable / count),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--validation", type=Path, nargs="+", required=True)
    p.add_argument("--horizon", type=int, default=12)
    args = p.parse_args()
    features, y, seeds = dataset(args.train, args.horizon)
    val, labels, held_out = dataset(args.validation, args.horizon)
    assert not seeds & held_out
    mean, scale = features.mean(0), np.maximum(features.std(0), 0.1)
    x, v = design(features, mean, scale), design(val, mean, scale)
    weights = fit(x, y)
    stock_w = fit(x[:, :2], y)
    output = dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights.tolist(),
        horizon=args.horizon,
        train_seeds=sorted(seeds),
        validation_seeds=sorted(held_out),
        source_sha256={
            str(path): sha256(path.read_bytes()).hexdigest()
            for path in [*args.train, *args.validation]
        },
        train=evaluate(x @ weights, y, features[:, 0]),
        validation=evaluate(v @ weights, labels, val[:, 0]),
        validation_stock_only=evaluate(v[:, :2] @ stock_w, labels, val[:, 0]),
    )
    with args.output.open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(output["validation"], output["validation_stock_only"])


if __name__ == "__main__":
    main()
