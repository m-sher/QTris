"""Fit the final policy projection to exact public MCTS targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from distill_preview import checkpoint_fingerprint, fit_network, ranking_metrics
from fit_pairs import publish_checkpoint
from public_mcts_labels import VALIDATION, load_fit_view


def metrics(data, rows, logits):
    ranked = data["ranked"][rows]
    scale = np.where(ranked, logits[rows], -np.inf)
    shift = scale - scale.max(axis=1, keepdims=True)
    log_p = shift - np.log(np.exp(shift).sum(axis=1, keepdims=True))
    target = data["target"][rows]
    loss = -np.sum(target * np.where(ranked, log_p, 0), axis=1).mean()
    choose = scale.argmax(axis=1)
    selected = data["selected_class"][rows]
    return dict(
        **ranking_metrics(data, rows, logits),
        cross_entropy=float(loss),
        brier=float(np.square(np.exp(log_p) - target).sum(axis=1).mean()),
        executed_choice_agreement=float(np.mean(choose == selected)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", choices=("visits", "selected"), default="visits")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=2.0)
    parser.add_argument(
        "--train-score-trunk",
        action="store_true",
        help="Fit the candidate score hidden layer with an anchor on its shared hazard predictions.",
    )
    parser.add_argument("--hazard-weight", type=float, default=2.0)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.epochs, args.batch_size) < 1
        or not 0 < args.hazard_weight < np.inf
        or not (0 < args.learning_rate < np.inf and 0 <= args.kl_weight < np.inf)
    ):
        parser.error("Choose a fresh checkpoint destination and valid fit settings")
    visits = args.target == "visits"
    data, train, valid, audit = load_fit_view(args.dataset, args.temperature, visits)
    expected = [source["profile"]["checkpoint_sha256"] for source in audit["sources"]]
    if not expected or not all(value and value == expected[0] for value in expected):
        raise ValueError("Training requires a pinned teacher checkpoint identity")
    data["target"] = data["visit_target" if visits else "policy_target"]

    import tensorflow as tf
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import resolve_checkpoint

    prefix = resolve_checkpoint(args.parent.resolve())
    fingerprint = checkpoint_fingerprint(prefix)
    if fingerprint != expected[0]:
        raise ValueError("Fit parent differs from the deep search teacher checkpoint")
    net, _, scale = load_placement_checkpoint(prefix, sims=0)
    trainable = {id(weight) for weight in net.score_top.trainable_variables}
    if args.train_score_trunk:
        trainable.update(id(weight) for weight in net.score_trunk.trainable_variables)
    risk = {"validation_split": VALIDATION} if args.train_score_trunk else None
    fixed = [(w, w.numpy().copy()) for w in net.weights if id(w) not in trainable]
    before, after, steps = fit_network(
        tf,
        net,
        data,
        train,
        args,
        np.random.default_rng(args.seed),
        score_top_only=not args.train_score_trunk,
        risk_audit=risk,
    )
    for weight, previous in fixed:
        np.testing.assert_array_equal(weight.numpy(), previous)
    folds = {
        name: dict(
            seeds=np.unique(data["group"][indices]).tolist(),
            before=metrics(data, indices, before),
            after=metrics(data, indices, after),
        )
        for name, indices in (("train", train), ("validation", valid))
    }
    report = dict(
        method="public-mcts-hazard-anchored-score-trunk"
        if args.train_score_trunk
        else "public-mcts-score-top-only",
        validation_hazards=risk,
        source=prefix,
        source_sha256=fingerprint,
        dataset_sha256=audit["sha256"],
        target=args.target,
        optimizer_steps=steps,
        settings=vars(args)
        | {
            "dataset": str(args.dataset),
            "parent": str(args.parent),
            "output": str(args.output),
        },
        frozen_encoder_and_risk_value_verified=not args.train_score_trunk,
        frozen_encoder_value_and_risk_projection_weights_verified=True,
        folds=folds,
        reserved_seeds=audit["reserved_seeds"],
        gameplay_acceptance="unmeasured",
    )
    publish_checkpoint(tf, net, prefix, scale, args.output.resolve(), report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
