"""Learn a correction to attention logits from the exact outcomes considered by MCTS."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from geometry_fit import features
from qtris.survival.geometry_residual import FEATURES, position_geometry


RIDGE = 0.03


def expanded(raw):
    return np.concatenate(
        (raw, np.maximum(raw - 1, 0), np.maximum(-raw - 1, 0)), axis=-1
    )


class SearchGeometryPrior:
    def __init__(self, artifact):
        if list(FEATURES) != artifact["features"]:
            raise ValueError("Exact geometry feature contract changed")
        self.mean, self.scale, self.weights = (
            np.asarray(artifact[k], np.float32) for k in ("mean", "scale", "weights")
        )

    def __call__(self, position):
        if (
            position.observation.b2b < 4
            or position.observation.pending
            or not position.features.known.all()
            or not position.features.board.any()
        ):
            return None
        x = np.clip((position_geometry(position) - self.mean) / self.scale, -5, 5)
        return np.clip(expanded(x) @ self.weights, -3, 3)


def collect(data, rows, model, engine):
    from distill_preview import pack_root
    from fit_pairs import INPUTS, batches

    raw = []
    prior = []
    labelled = []
    masks = []
    for group in batches(rows, 32):
        inputs = tuple(data[k][group] for k in INPUTS)
        pieces, state = inputs[1], inputs[2].astype(np.int32)
        boards = data["full_board"][group]
        batch = engine.enumerate(boards, pieces, state[:, 0], state[:, 1])
        segments = zip(batch.offsets[:-1], batch.offsets[1:], strict=True)
        for i, (start, end) in enumerate(segments):
            encoded = pack_root(
                boards[i], pieces[i], *state[i, :2], batch.moves[start:end]
            )
            if any(
                not np.array_equal(encoded[key], data[key][group[i]]) for key in INPUTS
            ):
                raise ValueError(f"Native placement inputs differ at row {group[i]}")
        scores = model.policy_value(inputs)[0].numpy()
        worlds = [
            SimpleNamespace(bank=b, combo=c, board=brd)
            for (b, c, _), brd in zip(state, boards, strict=True)
        ]
        x, eligible = features(worlds, batch, scores.shape[1])
        ids = data["class_ids"][group]
        if (
            not np.array_equal(eligible, ids >= 0)
            or not np.isfinite(scores[eligible]).all()
        ):
            raise ValueError(
                "Native admission or parent logits disagree with the labels"
            )
        # Keep one representative per physical class, using the strongest parent prior.
        order = np.argsort(-scores, axis=1, kind="stable")
        valid = np.zeros_like(eligible)
        for j, sorted_slots in enumerate(order):
            seen = {}
            for slot in sorted_slots:
                k = ids[j, slot]
                if k < 0:
                    continue
                if k not in seen:
                    valid[j, slot] = True
                    seen[k] = slot
                elif not np.array_equal(x[j, slot], x[j, seen[k]]):
                    raise ValueError(
                        "Physical class includes different geometry features"
                    )
        target = (ids == data["selected_class"][group, None]) & valid
        if not np.all(target.sum(1) == 1):
            raise ValueError("Every root needs one admitted selected class")
        raw.append(x)
        prior.append(scores)
        labelled.extend(target.argmax(1))
        masks.append(valid)
    return (
        np.concatenate(raw),
        np.concatenate(prior),
        np.asarray(labelled),
        np.concatenate(masks),
    )


def loss_and_probabilities(pred, target):
    shifted = pred - pred.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    total = exponent.sum(axis=1, keepdims=True)
    if target.ndim == 1:
        observed = shifted[np.arange(len(target)), target]
    else:
        observed = (target * np.where(target > 0, shifted, 0.0)).sum(axis=1)
    loss = np.log(total[:, 0]) - observed
    return loss, exponent / total


def objective(w, x, logits, target, *, derivatives=False):
    loss, prob = loss_and_probabilities(logits + x @ w, target)
    value = float(loss.mean() + 0.5 * RIDGE * (w @ w))
    if not derivatives:
        return value
    n = len(target)
    expected = np.einsum("bi,bik->bk", prob, x)
    observed = (
        x[np.arange(n), target]
        if target.ndim == 1
        else np.einsum("bi,bik->bk", target, x)
    )
    gradient = (expected - observed).mean(axis=0) + RIDGE * w
    flat = x.reshape(-1, x.shape[-1])
    second = flat.T @ (prob[..., None] * x).reshape(flat.shape)
    hessian = (second - expected.T @ expected) / n + RIDGE * np.eye(len(w))
    return value, gradient, hessian


def fit(x, logits, target):
    w = np.zeros(x.shape[-1])
    for iteration in range(40):
        value, gradient, hessian = objective(w, x, logits, target, derivatives=True)
        residual = float(np.linalg.norm(gradient, ord=np.inf))
        if residual <= 1e-7:
            return w, dict(iterations=iteration, max_gradient=residual, loss=value)
        direction = np.linalg.solve(hessian, gradient)
        decrease = gradient @ direction
        for trial in range(20):
            step = 0.5**trial
            update = w - step * direction
            if objective(update, x, logits, target) <= value - 1e-4 * step * decrease:
                w = update
                break
        else:
            raise RuntimeError("Geometry fit line search did not reduce the objective")
    raise RuntimeError("Geometry fit did not converge")


def metrics(x, logits, target, weights):
    def scores(pred):
        loss, _ = loss_and_probabilities(pred, target)
        return dict(
            n=len(target),
            top1=float(np.mean(pred.argmax(1) == target)),
            cross_entropy=float(loss.mean()),
        )

    correction = x @ weights
    deployed = logits + correction.clip(-3, 3)
    return dict(
        parent=scores(logits),
        unclipped=scores(logits + correction),
        deployed=scores(deployed),
        changed_top_rate=float(np.mean(logits.argmax(1) != deployed.argmax(1))),
    )


def fit_partition(raw, logits, target, allowed, train, val):
    seen = raw[train][allowed[train]].astype(np.float64)
    mean, scale = seen.mean(0), seen.std(0).clip(0.25, None)
    x = expanded(np.clip((raw[train] - mean) / scale, -5, 5))
    weights, convergence = fit(x, logits[train], target[train])
    train_metrics = metrics(x, logits[train], target[train], weights)
    val_x = expanded(np.clip((raw[val] - mean) / scale, -5, 5))
    val_metrics = metrics(val_x, logits[val], target[val], weights)
    return mean, scale, weights, convergence, train_metrics, val_metrics


def main():
    from distill_preview import checkpoint_fingerprint
    from offline_frontier import native_modules
    from public_mcts_labels import load_fit_view

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    data, tr, va, audit = load_fit_view(args.dataset, 1)
    support = (
        (data["full_board"].any(1))
        & (data["state"][:, 0] >= 4)
        & data["search_selected"]
    )
    tr = tr[support[tr]]
    va = va[support[va]]
    if not len(tr) or not len(va):
        raise ValueError("Training and validation each need supported MCTS roots")
    ids = np.r_[tr, va]
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import resolve_checkpoint

    prefix = resolve_checkpoint(args.checkpoint)
    hashes = checkpoint_fingerprint(prefix)
    assert all(s["profile"]["checkpoint_sha256"] == hashes for s in audit["sources"])
    model, _, _ = load_placement_checkpoint(prefix, sims=0)
    raw, logits, target, allowed = collect(
        data, ids, model, native_modules()[0](max_holes=50)
    )
    train = np.arange(len(tr))
    val = np.arange(len(tr), len(ids))
    fixed = np.where(allowed, logits, -np.inf).astype(float)
    mean, scale, weights, convergence, train_metrics, val_metrics = fit_partition(
        raw, fixed, target, allowed, train, val
    )
    seeds = data["group"][ids]
    train_seeds = np.unique(seeds[train])
    folds = []
    if len(train_seeds) >= 2:
        for held in np.array_split(train_seeds, min(4, len(train_seeds))):
            use = np.isin(seeds[train], held)
            _, _, _, _, _, fold = fit_partition(
                raw, fixed, target, allowed, train[~use], train[use]
            )
            folds.append(dict(seeds=held.tolist(), **fold))
    artifact = dict(
        features=list(FEATURES),
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights.tolist(),
        dataset_sha256=sha256(args.dataset.read_bytes()).hexdigest(),
        checkpoint_sha256=hashes,
        train_seeds=train_seeds.tolist(),
        validation_seeds=np.unique(seeds[val]).tolist(),
        optimizer=dict(method="damped_newton", ridge=RIDGE, **convergence),
        train=train_metrics,
        validation=val_metrics,
        cross_validation=folds,
    )
    with args.output.open("x") as f:
        json.dump(artifact, f, indent=2)
    print(train_metrics, val_metrics, flush=True)


if __name__ == "__main__":
    main()
