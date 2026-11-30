"""Fit a placement policy's score layers on matched action preferences."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qtris.data.placement_features import (
    MCTS_CANDIDATE_CAPACITY as CAPACITY,
    MODEL_ROWS,
    PLACEMENT_FEATURE_DIM,
)

INPUTS = ("board", "pieces", "state", "placements", "mask")
SPECS = {
    "board": ((MODEL_ROWS, 10, 1), np.float32),
    "pieces": ((7,), np.int64),
    "state": ((3,), np.float32),
    "placements": ((CAPACITY, PLACEMENT_FEATURE_DIM), np.float32),
    "mask": ((CAPACITY,), np.bool_),
    "winner": ((), np.int32),
    "loser": ((), np.int32),
}


def read_pairs(path):
    """Read legal, distinct candidate pairs with per-row weights and group IDs."""
    with np.load(path, allow_pickle=False) as source:
        data = {name: source[name] for name in (*SPECS, "weight", "group")}
    count = data["winner"].size
    for name, (shape, dtype) in SPECS.items():
        if data[name].shape != (count, *shape) or data[name].dtype != dtype:
            raise ValueError(f"Invalid {name} shape or dtype")
    weights, groups = data["weight"], data["group"]
    if weights.shape != (count,) or not np.issubdtype(weights.dtype, np.floating):
        raise ValueError("weight must be a floating-point vector")
    if groups.shape != (count,) or not np.issubdtype(groups.dtype, np.integer):
        raise ValueError("group must be an integer vector")
    if not count or not all(
        np.isfinite(data[name]).all() for name in (*INPUTS, "weight")
    ):
        raise ValueError(
            "A nonempty dataset with finite inputs and weights is required"
        )
    if np.any(weights < 0):
        raise ValueError("pair weights must be nonnegative")
    winner, loser = data["winner"], data["loser"]
    rows = np.arange(count)
    if (
        np.any((winner < 0) | (winner >= CAPACITY))
        or np.any((loser < 0) | (loser >= CAPACITY))
        or np.any(winner == loser)
        or not np.all(data["mask"][rows, winner] & data["mask"][rows, loser])
    ):
        raise ValueError("Each pair must name two distinct legal candidates")
    return data


def split_groups(groups, weights, held_out_groups, rng):
    """Split whole groups and require positive total weight in both partitions."""
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("A grouped holdout requires at least two groups")
    held_out_groups = (
        np.asarray(held_out_groups)
        if held_out_groups
        else rng.permutation(unique)[: max(1, len(unique) // 4)]
    )
    if not np.isin(held_out_groups, unique).all():
        raise ValueError("An explicit held-out group is absent from the dataset")
    held_out = np.isin(groups, held_out_groups)
    train, test = np.flatnonzero(~held_out), np.flatnonzero(held_out)
    if not weights[train].any() or not weights[test].any():
        raise ValueError("Training and held-out groups each need positive pair weights")
    return train, test


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def fit(tf, network, data, train, args, rng):
    """Cache frozen candidate representations and update only policy score layers."""
    trainable = (
        network.score_trunk.trainable_variables + network.score_top.trainable_variables
    )

    @tf.function(reduce_retracing=True)
    def representation(board, pieces, state, placements):
        piece_tokens, board_tokens, _ = network.process_obs((board, pieces, state))
        context = tf.concat([board_tokens, piece_tokens], axis=1)
        decoded = network.move_encoder(placements, training=False)
        for layer in network.cand_decoder_layers:
            decoded, _ = layer([context, decoded], training=False)
        return decoded

    def score(decoded):
        hidden = network.score_trunk(decoded, training=False)
        return tf.squeeze(network.score_top(hidden), axis=-1)

    rows = np.arange(len(data["winner"]))
    decoded = np.concatenate(
        [
            representation(*(data[name][batch] for name in INPUTS[:-1])).numpy()
            for batch in batches(rows, args.batch_size)
        ]
    )

    def all_logits():
        return np.concatenate(
            [score(decoded[batch]).numpy() for batch in batches(rows, args.batch_size)]
        )

    original = all_logits()
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)

    @tf.function(reduce_retracing=True)
    def train_batch(features, teacher, mask, winner, loser, weights):
        with tf.GradientTape() as tape:
            logits = score(features)
            margin = tf.gather(logits, winner, batch_dims=1) - tf.gather(
                logits, loser, batch_dims=1
            )
            pair_loss = tf.math.divide_no_nan(
                tf.reduce_sum(weights * tf.nn.softplus(-margin)), tf.reduce_sum(weights)
            )
            teacher_logp = tf.nn.log_softmax(tf.where(mask, teacher, -1e9))
            student_logp = tf.nn.log_softmax(tf.where(mask, logits, -1e9))
            kl = tf.reduce_mean(
                tf.reduce_sum(
                    tf.exp(teacher_logp) * (teacher_logp - student_logp), axis=1
                )
            )
            loss = pair_loss + args.kl_weight * kl
        gradients = tape.gradient(loss, trainable)
        optimizer.apply_gradients(zip(gradients, trainable))

    weights = data["weight"].astype(np.float32)
    for _ in range(args.epochs):
        for batch in batches(rng.permutation(train), args.batch_size):
            train_batch(
                decoded[batch],
                original[batch],
                data["mask"][batch],
                data["winner"][batch],
                data["loser"][batch],
                weights[batch],
            )
    return original, all_logits(), int(optimizer.iterations.numpy())


def diagnostics(data, rows, original, fitted):
    """Measure pair agreement and masked policy drift on a selected partition."""
    weight = data["weight"][rows]
    mask = data["mask"][rows]
    winner = data["winner"][rows]
    loser = data["loser"][rows]
    position = np.arange(len(rows))
    original, fitted = (
        np.where(mask, logits[rows].astype(np.float64), -1e9)
        for logits in (original, fitted)
    )

    def pair_metrics(logits):
        margin = logits[position, winner] - logits[position, loser]
        if not weight.any():
            return dict(pair_accuracy=None, pair_loss=None, mean_margin=None)
        return dict(
            pair_accuracy=float(
                np.average((margin > 0) + 0.5 * (margin == 0), weights=weight)
            ),
            pair_loss=float(np.average(np.logaddexp(0, -margin), weights=weight)),
            mean_margin=float(np.average(margin, weights=weight)),
        )

    original_logp = original - np.logaddexp.reduce(original, axis=1, keepdims=True)
    fitted_logp = fitted - np.logaddexp.reduce(fitted, axis=1, keepdims=True)
    kl = np.sum(np.exp(original_logp) * (original_logp - fitted_logp), axis=1)
    return dict(
        pairs=len(rows),
        weight=float(weight.sum()),
        before=pair_metrics(original),
        after=pair_metrics(fitted),
        mean_anchor_kl=float(kl.mean()),
        top_placement_changed=float(np.mean(original.argmax(1) != fitted.argmax(1))),
    )


def publish_checkpoint(tf, network, source_prefix, source_scale, output, report):
    """Save the fitted weights and verify them through the placement checkpoint loader."""
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import load_profile

    profile = load_profile(source_prefix)
    checkpoint_fields = {"model": network}
    if profile is None:
        checkpoint_fields["return_scale"] = tf.Variable(source_scale, trainable=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".paired-fit-", dir=output.parent) as temp:
        stage = Path(temp) / "checkpoint"
        checkpoint = tf.train.Checkpoint(**checkpoint_fields)
        prefix = tf.train.CheckpointManager(
            checkpoint, str(stage), max_to_keep=1
        ).save()
        if profile is not None:
            Path(prefix + ".objective.json").write_text(
                json.dumps(profile, indent=2) + "\n"
            )
        restored, _, restored_scale = load_placement_checkpoint(stage)
        for actual, expected in zip(restored.weights, network.weights, strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        np.testing.assert_allclose(restored_scale, source_scale, rtol=1e-6, atol=0)
        report["checkpoint"] = str(output / Path(prefix).name)
        (stage / "paired_fit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Matched pairs NPZ file")
    parser.add_argument("checkpoint", type=Path, help="Source placement checkpoint")
    parser.add_argument("output", type=Path, help="Fresh destination directory")
    parser.add_argument("--holdout-group", action="append", type=int)
    parser.add_argument("--seed", type=int, default=31000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--kl-weight", type=float, default=2.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a fresh directory")
    if args.epochs < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("epochs and batch size must be positive and seed nonnegative")
    if not 0 < args.learning_rate <= 1 or not 0 < args.kl_weight < np.inf:
        parser.error(
            "learning rate must be in (0, 1] and KL weight positive and finite"
        )

    data = read_pairs(args.pairs)
    rng = np.random.default_rng(args.seed)
    group = data["group"]
    train, test = split_groups(group, data["weight"], args.holdout_group, rng)

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import resolve_checkpoint

    source = resolve_checkpoint(args.checkpoint.resolve())
    network, _, scale = load_placement_checkpoint(source)
    original, fitted, updates = fit(tf, network, data, train, args, rng)
    report = dict(
        source=source,
        dataset=str(args.pairs.resolve()),
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        kl_weight=args.kl_weight,
        optimizer_steps=updates,
        train_groups=np.unique(group[train]).tolist(),
        held_out_groups=np.unique(group[test]).tolist(),
        train=diagnostics(data, train, original, fitted),
        held_out=diagnostics(data, test, original, fitted),
        groups={
            int(g): diagnostics(data, np.flatnonzero(group == g), original, fitted)
            for g in np.unique(group)
        },
    )
    publish_checkpoint(tf, network, source, scale, args.output.resolve(), report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
