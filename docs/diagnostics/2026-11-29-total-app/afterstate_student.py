"""Fit a public afterstate ranking residual to a continuous bank-preserving teacher game."""

import argparse
from itertools import islice, pairwise
import json
from pathlib import Path

import numpy as np

from archives import snapshot_rows
from branches import Rollouts, World, visible_inputs


BITS = np.arange(10, dtype=np.uint16)
IDENTITY = np.eye(8, dtype=np.float32)
WIDTH = 128


def features(worlds, batch):
    counts = np.diff(batch.offsets)
    row = np.repeat(np.arange(len(worlds)), counts)
    slot = np.arange(len(row)) - batch.offsets[row]
    use = slot < WIDTH
    row, slot = row[use], slot[use]
    boards = batch.boards[use]
    cells = (boards[:, :, None] >> BITS) & 1
    height = np.max(cells * np.arange(40, 0, -1)[None, :, None], axis=1)
    holes = height - cells.sum(axis=1)
    max_height = height.max(axis=1)
    top = np.minimum(40 - max_height[:, None] + np.arange(8)[None, :], 39)
    surface = cells[np.arange(len(row))[:, None], top]
    bank, combo, lines, attack, died = batch.effects[use].T
    before_bank = np.asarray([w.bank for w in worlds])[row]
    after_pieces = batch.next_pieces[use].clip(0, 7)
    flat = np.column_stack(
        (
            cells[:, -10:].reshape(len(row), -1),
            surface.reshape(len(row), -1),
            np.minimum(height, 25) / 16,
            np.minimum(holes, 16) / 8,
            np.clip(np.diff(height), -8, 8) / 4,
            cells[:, -10:].sum(axis=2) / 10,
            IDENTITY[after_pieces].reshape(len(row), -1),
            lines / 4,
            attack / 6,
            np.clip(combo, -1, 6) / 5,
            bank > before_bank,
            before_bank >= 0,
            bank >= 4,
            max_height / 20,
            np.sum(boards, axis=1) == 0,
            np.minimum(batch.board_cost[use], 400) / 100,
        )
    ).astype(np.float32)
    data = np.zeros((len(worlds), WIDTH, flat.shape[-1]), np.float32)
    data[row, slot] = flat
    valid = np.zeros((len(worlds), WIDTH), bool)
    valid[row, slot] = (bank >= before_bank) & (died == 0)
    return data, valid


class Ranker:
    def __init__(self, path, blend=1.0):
        with np.load(path) as f:
            self.weights = [f[f"w{i}"] for i in range(6)]
        self.blend = blend

    def score(self, worlds, batch, logits):
        x, _ = features(worlds, batch)
        for weight, bias in zip(self.weights[::2], self.weights[1::2]):
            x = x @ weight + bias
            if len(bias) > 1:
                np.maximum(x, 0, out=x)
        return logits[: len(worlds)] + self.blend * x[..., 0]


def packed(board):
    result = np.zeros(40, dtype=np.uint16)
    result[-24:] = np.sum(board * (1 << BITS), axis=1)
    return result


def prepare(args, student):
    rows = islice(snapshot_rows(args.snapshot), args.start, args.start + args.count + 1)
    transitions = iter(pairwise(rows))
    inputs, priors, masks, labels, archives = [], [], [], [], []
    index = args.start
    while roots := list(islice(transitions, 32)):
        worlds = [
            World(packed(r[1]), r[4][:7], *map(int, r[0][:2]), np.empty(0))
            for r, _ in roots
        ]
        batch = student.engine.enumerate(
            np.stack([w.board for w in worlds]),
            np.stack([w.pieces for w in worlds]),
            [w.bank for w in worlds],
            [w.combo for w in worlds],
        )
        dense, valid = features(worlds, batch)
        prior = student.logits(visible_inputs(worlds, batch))
        for i, (root, after) in enumerate(roots):
            index += 1
            start, stop = batch.offsets[i : i + 2]
            if stop - start > WIDTH or root[0][2] or after[0][2]:
                continue
            pieces = batch.next_pieces[start:stop]
            compatible = ((pieces < 0) | (pieces == after[4][:7])).all(axis=1)
            match = compatible & (batch.boards[start:stop] == packed(after[1])).all(
                axis=1
            )
            match &= (batch.effects[start:stop, :2] == after[0][:2]).all(axis=1)
            label = np.zeros(WIDTH, bool)
            label[: stop - start] = match
            label &= valid[i]
            if not label.any() or (label == valid[i]).all():
                continue
            inputs.append(dense[i].astype(np.float16))
            priors.append(prior[i])
            masks.append(valid[i])
            labels.append(label)
            archives.append(index - 1)
    return tuple(map(np.asarray, (inputs, priors, masks, labels, archives)))


def fit(args):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    student = Rollouts(args.checkpoint)
    x, prior, mask, label, index = prepare(args, student)
    train = np.flatnonzero(((index - args.start) // 500) % 5 != 4)
    valid = np.flatnonzero(((index - args.start) // 500) % 5 == 4)
    if not len(valid) or not len(train):
        raise ValueError("Need separate training and validation blocks")
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(96, activation="relu"),
            tf.keras.layers.Dense(48, activation="relu"),
            tf.keras.layers.Dense(
                1, kernel_initializer="zeros", bias_initializer="zeros"
            ),
        ]
    )
    model.build((None, WIDTH, x.shape[-1]))
    opt = tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=0.001)
    opt.build(model.trainable_weights)
    rng = np.random.default_rng(args.seed)

    @tf.function(reduce_retracing=True)
    def objective(features, prior, mask, labels, train):
        with tf.GradientTape() as tape:
            raw = prior + tf.squeeze(model(tf.cast(features, tf.float32)), axis=-1)
            logits = tf.where(mask, raw, -1e5)
            targets = tf.where(labels, raw, -1e5)
            loss = tf.reduce_mean(
                tf.reduce_logsumexp(logits, 1) - tf.reduce_logsumexp(targets, 1)
            )
        if train:
            opt.apply_gradients(
                zip(
                    tape.gradient(loss, model.trainable_weights),
                    model.trainable_weights,
                )
            )
        best = tf.argmax(logits, axis=1)
        return loss, tf.reduce_mean(
            tf.cast(tf.gather(labels, best, batch_dims=1), tf.float32)
        )

    def metrics(indices, training=False):
        result = []
        for start in range(0, len(indices), args.batch):
            j = indices[start : start + args.batch]
            loss, accuracy = objective(x[j], prior[j], mask[j], label[j], training)
            result.append((len(j), float(loss), float(accuracy)))
        rows, loss, acc = np.asarray(result).T
        return dict(
            loss=float(np.average(loss, weights=rows)),
            accuracy=float(np.average(acc, weights=rows)),
        )

    report = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        features=x.shape[-1],
        eligible=len(x),
        training=len(train),
        validation=len(valid),
        baseline=metrics(valid),
        epochs=[],
    )
    best = float("inf")
    for epoch in range(args.epochs):
        training = metrics(rng.permutation(train), True)
        validation = metrics(valid)
        report["epochs"].append(
            dict(epoch=epoch + 1, training=training, validation=validation)
        )
        if validation["loss"] < best:
            best = validation["loss"]
            report["selected_epoch"] = epoch + 1
            np.savez(
                args.output, **{f"w{i}": w for i, w in enumerate(model.get_weights())}
            )
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
        print(epoch + 1, training, validation, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--checkpoint", default="checkpoints/1v1_placement_az/ckpt-1325"
    )
    parser.add_argument("--start", type=int, default=29992)
    parser.add_argument("--count", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=72000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.001)
    fit(parser.parse_args())
