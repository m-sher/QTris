"""Fit the attention player's policy projection to paired 32-lock fork outcomes."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from distill_preview import checkpoint_fingerprint
from fit_pairs import INPUTS, publish_checkpoint
from qtris.demo.loading import load_placement_checkpoint
from qtris.training.attack_risk import resolve_checkpoint


def main():
    p = ArgumentParser(description=__doc__)
    for n in ("pairs", "dataset", "parent", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--credit-weighted", action="store_true")
    p.add_argument("--balance-origins", action="store_true")
    a = p.parse_args()
    if a.out.exists() or not tf.config.list_physical_devices("GPU"):
        p.error("A fresh output and a GPU are required")
    tf.config.set_soft_device_placement(False)
    evidence = json.loads(a.pairs.read_bytes())
    raw = np.load(a.dataset, allow_pickle=False)
    assert sha256(a.dataset.read_bytes()).hexdigest() == evidence["dataset_sha256"]
    rows = evidence["pairs"]
    ix = [r["row"] for r in rows]
    masks = raw["class_ids"][ix]
    la = np.array([r["left"] for r in rows])
    ra = np.array([r["right"] for r in rows])
    delta = [np.array(r["tenths"], float) / 10 for r in rows]
    # Laplace smoothing keeps four-tail estimates away from absolute certainty.
    votes = np.array(
        [(1 + (v > 0).sum() + 0.5 * (v == 0).sum()) / (len(v) + 2) for v in delta],
        np.float32,
    )
    mean = np.array([v.mean() for v in delta])
    train = np.flatnonzero([r["seed"] in evidence["train_seeds"] for r in rows])
    valid = np.flatnonzero([r["seed"] in evidence["validation_seeds"] for r in rows])
    pools = [train]
    if a.balance_origins:
        origins = sorted({rows[i]["origin"] for i in train})
        if len(origins) != 2:
            raise ValueError("Expected legacy and deployed-controller training pairs")
        pools = [
            np.array([i for i in train if rows[i]["origin"] == source])
            for source in origins
        ]
    weights = np.ones(len(rows), dtype=np.float32)
    if a.credit_weighted:
        # Weight each tail by the credits lost by choosing its lower-return move.
        positive = np.array([np.maximum(v, 0).mean() for v in delta])
        negative = np.array([np.maximum(-v, 0).mean() for v in delta])
        weights = (positive + negative + 0.5).astype(np.float32)
        votes = ((positive + 0.25) / weights).astype(np.float32)
        weights /= np.mean([weights[pool].mean() for pool in pools])
    seeds = raw["group"][ix]
    assert set(seeds[train]).isdisjoint(seeds[valid]) and len(train) + len(
        valid
    ) == len(rows)
    rng = np.random.default_rng(20261202)
    prefix = resolve_checkpoint(a.parent.resolve())
    manifest = json.loads(a.dataset.with_suffix(".json").read_bytes())
    fingerprint = checkpoint_fingerprint(prefix)
    assert all(
        source["profile"]["checkpoint_sha256"] == fingerprint
        for source in manifest["sources"]
    )
    with tf.device("/GPU:0"):
        net, _, scale = load_placement_checkpoint(prefix)
        kernel = net.score_top.kernel
        initial = [v.numpy().copy() for v in net.weights]
        features = []
        reference = []
        values = []
        risks = []
        for b in np.array_split(np.arange(len(rows)), (len(rows) + 15) // 16):
            args = tuple(raw[n][np.array(ix)[b]] for n in INPUTS)
            piece, board, _ = net.process_obs(args[:3], training=False)
            f = net.candidate_features(
                tf.concat([board, piece], axis=1), args[3], training=False
            )
            lg, v, h = net.attack_risk(args, training=False)
            features.extend(f.numpy())
            reference.extend(lg.numpy())
            values.extend(v.numpy())
            risks.extend(h.numpy())
        features = tf.constant(np.array(features))
        reference = tf.constant(np.array(reference))
        n = len(masks)
        pair_l = tf.constant(masks == la[:, None])
        pair_r = tf.constant(masks == ra[:, None])
        admitted = tf.constant(masks >= 0)
        targets = tf.constant(votes)
        sample_weights = tf.constant(weights)
        opt = tf.keras.optimizers.Adam(0.002, clipnorm=1.0)

        def margins(x, left, right):
            return tf.reduce_max(tf.where(left, x, -1e9), axis=1) - tf.reduce_max(
                tf.where(right, x, -1e9), axis=1
            )

        @tf.function
        def update(b):
            f = tf.gather(features, b)
            legal = tf.gather(admitted, b)
            old = tf.nn.log_softmax(tf.where(legal, tf.gather(reference, b), -1e9))
            with tf.GradientTape() as tape:
                x = tf.squeeze(net.score_top(f), axis=-1)
                logp = tf.nn.log_softmax(tf.where(legal, x, -1e9))
                kl = tf.reduce_mean(tf.reduce_sum(tf.exp(old) * (old - logp), axis=1))
                m = margins(x, tf.gather(pair_l, b), tf.gather(pair_r, b))
                loss = (
                    tf.reduce_mean(
                        tf.gather(sample_weights, b)
                        * tf.nn.sigmoid_cross_entropy_with_logits(
                            labels=tf.gather(targets, b), logits=m
                        )
                    )
                    + kl
                )
            opt.apply_gradients([(tape.gradient(loss, kernel), kernel)])
            return loss

        def assess():
            logits = tf.squeeze(net.score_top(features), axis=-1)
            m = margins(logits, pair_l, pair_r).numpy()
            best_slot = np.argmax(np.where(masks >= 0, logits.numpy(), -np.inf), axis=1)
            top_classes = masks[np.arange(len(rows)), best_slot]

            def summarize(b):
                return dict(
                    rows=len(b),
                    cross_entropy=float(
                        np.mean(np.logaddexp(0, m[b]) - votes[b] * m[b])
                    ),
                    credit_above_right=float(np.mean((m[b] > 0) * mean[b])),
                    favors_left=int(sum(m[b] > 0)),
                )

            out = dict(
                train=summarize(train),
                validation=summarize(valid),
                margins=m.tolist(),
                top_classes=top_classes.tolist(),
            )
            origins = {r.get("origin") for r in rows} - {None}
            if origins:
                out["held_out_by_source"] = {}
                for origin in sorted(origins):
                    subset = np.array(
                        [i for i in valid if rows[i]["origin"] == origin], dtype=int
                    )
                    if len(subset):
                        out["held_out_by_source"][origin] = summarize(subset)
            return out

        before = assess()
        for _ in range(96):
            size = 16 // len(pools)
            b = np.concatenate(
                [rng.choice(pool, size, replace=len(pool) < size) for pool in pools]
            )
            loss = update(tf.constant(b))
        assert "GPU:0" in loss.device and np.isfinite(float(loss))
        after = assess()
        for v, v0 in zip(net.weights, initial, strict=True):
            if v is not kernel:
                np.testing.assert_array_equal(v.numpy(), v0)
        drift = float(
            np.max(
                abs(
                    kernel.numpy()
                    - initial[next(i for i, v in enumerate(net.weights) if v is kernel)]
                )
            )
        )
        assert drift > 0
        for b in np.array_split(np.arange(n), (n + 15) // 16):
            inputs = tuple(raw[k][np.array(ix)[b]] for k in INPUTS)
            _, v, h = net.attack_risk(inputs, training=False)
            np.testing.assert_array_equal(v.numpy(), np.array(values)[b])
            np.testing.assert_array_equal(h.numpy(), np.array(risks)[b])
        report = dict(
            method="32-lock common-tail policy projection",
            source_sha256=checkpoint_fingerprint(prefix),
            labels_sha256=sha256(a.pairs.read_bytes()).hexdigest(),
            gpu=loss.device,
            credit_weighted=a.credit_weighted,
            balanced_training_sources=a.balance_origins,
            optimizer_steps=96,
            learning_rate=0.002,
            batch=16,
            seed=20261202,
            max_kernel_change=drift,
            train_seeds=evidence["train_seeds"],
            validation_seeds=evidence["validation_seeds"],
            before=before,
            after=after,
        )
        publish_checkpoint(tf, net, prefix, scale, a.out.resolve(), report)
    print(
        json.dumps({k: report[k]["validation"] for k in ("before", "after")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
