"""Fine-tune the piece-to-board attention used by the public MCTS fallback."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from distill_preview import checkpoint_fingerprint
from fit_pairs import INPUTS, publish_checkpoint
from fit_public_mcts_prior import metrics
from public_mcts_labels import load_fit_view
from qtris.demo.loading import load_placement_checkpoint
from qtris.training.attack_risk import resolve_checkpoint


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists() or not tf.config.list_physical_devices("GPU"):
        parser.error("A fresh output and a GPU are required for this trial")
    tf.config.set_soft_device_placement(False)
    data, train, validation, audit = load_fit_view(args.labels, 1, False)
    data["target"] = data["policy_target"]
    prefix = resolve_checkpoint(args.parent.resolve())
    identity = checkpoint_fingerprint(prefix)
    assert all(s["profile"]["checkpoint_sha256"] == identity for s in audit["sources"])
    rng = np.random.default_rng(20261201)
    with tf.device("/GPU:0"):
        student, _, scale = load_placement_checkpoint(prefix)
        teacher, _, _ = load_placement_checkpoint(prefix)
        weights = student.piece_decoder_layers[-1].cross_attention.trainable_variables
        original = [w.numpy().copy() for w in weights]
        optimizer = tf.keras.optimizers.Adam(2e-5, clipnorm=1)

        def class_logits(raw, ids):
            batch, width = tf.shape(raw)[0], tf.shape(raw)[1]
            index = tf.maximum(ids, 0) + width * tf.range(batch)[:, None]
            pooled = tf.math.unsorted_segment_max(
                tf.reshape(tf.where(ids >= 0, raw, -1e9), [-1]),
                tf.reshape(index, [-1]),
                batch * width,
            )
            return tf.reshape(pooled, tf.shape(raw))

        @tf.function(reduce_retracing=True)
        def update(inputs, ids, ranked, targets):
            baseline, value, hazard = teacher.attack_risk(inputs, training=False)
            anchor = tf.nn.log_softmax(class_logits(baseline, ids))
            with tf.GradientTape() as tape:
                raw, v, h = student.attack_risk(inputs, training=False)
                logits = class_logits(raw, ids)
                lp = tf.nn.log_softmax(tf.where(ranked, logits, -1e9))
                policy_loss = -tf.reduce_mean(tf.reduce_sum(targets * lp, axis=1))
                kl = tf.reduce_mean(
                    tf.reduce_sum(
                        tf.exp(anchor) * (anchor - tf.nn.log_softmax(logits)), axis=1
                    )
                )
                drift = tf.reduce_mean(tf.square(v - value)) + tf.reduce_mean(
                    tf.boolean_mask(tf.square(h - hazard), ids >= 0)
                )
                loss = policy_loss + kl + 4 * drift
            optimizer.apply_gradients(
                zip(tape.gradient(loss, weights), weights, strict=True)
            )
            return loss

        def inputs(rows):
            return tuple(tf.convert_to_tensor(data[k][rows]) for k in INPUTS)

        def assess(net):
            result = []
            for rows in np.array_split(validation, (len(validation) + 15) // 16):
                raw, _, _ = net.attack_risk(inputs(rows), training=False)
                result.append(
                    class_logits(
                        raw, tf.constant(data["class_ids"][rows], tf.int32)
                    ).numpy()
                )
            subset = {
                k: data[k][validation]
                for k in ("ranked", "target", "selected_class", "scores")
            }
            return metrics(subset, np.arange(len(validation)), np.concatenate(result))

        before = assess(student)
        for rows in np.array_split(rng.choice(train, 2048, replace=False), 128):
            loss = update(
                inputs(rows),
                tf.constant(data["class_ids"][rows], tf.int32),
                data["ranked"][rows],
                data["target"][rows],
            )
        assert np.isfinite(float(loss.numpy())) and "GPU:0" in loss.device
        after = assess(student)
        selected = {id(w) for w in weights}
        for new, old in zip(student.weights, teacher.weights, strict=True):
            if id(new) not in selected:
                np.testing.assert_array_equal(new.numpy(), old.numpy())
        changes = [
            float(np.max(np.abs(w.numpy() - v)))
            for w, v in zip(weights, original, strict=True)
        ]
        assert max(changes) > 0
        report = dict(
            method="last-piece-decoder-cross-attention",
            device=loss.device,
            gpu=tf.config.experimental.get_device_details(
                tf.config.list_physical_devices("GPU")[0]
            ).get("device_name"),
            source_sha256=identity,
            dataset_sha256=audit["sha256"],
            seed=20261201,
            optimizer_steps=int(optimizer.iterations.numpy()),
            batch=16,
            learning_rate=2e-5,
            validation_rows=len(validation),
            validation_before=before,
            validation_after=after,
            train_seeds=np.unique(data["group"][train]).tolist(),
            validation_seeds=np.unique(data["group"][validation]).tolist(),
            max_weight_changes=changes,
        )
    publish_checkpoint(tf, student, prefix, scale, args.out.resolve(), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
