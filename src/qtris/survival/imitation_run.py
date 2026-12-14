"""Train and review a zero-garbage fallback imitation bundle."""

import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .controller import Controller
from .experiment import (
    FALLBACK_POLICY,
    GATE,
    IMITATION_METHOD,
    OBSERVATION,
    RULES,
    open_controller,
    read_bundle,
    save_json,
)
from .game import PressureLaw
from .imitation import collect_imitation_episode, make_imitation_train_step
from .model import CANDIDATE_INPUTS, INPUT_SPECS, Provenance, read_manifest
from .worker import InferenceWorker


def _collect(controller, seeds, steps, directory):
    rows = []
    reasons = Counter()
    agreement = cost_delta = 0
    for seed in seeds:
        episode = []
        for lock, inputs, labels in collect_imitation_episode(controller, seed, steps):
            for name in ("board", "afterboards"):
                inputs[name] = inputs[name].astype(bool)
            episode.append((lock, inputs, labels))
            reasons[str(labels["rollout_reason"][0])] += 1
            agreement += int(
                np.array_equal(labels["teacher_keys"], labels["played_keys"])
            )
            cost_delta += float(
                labels["played_board_cost"][0] - labels["teacher_board_cost"][0]
            )
        if not episode:
            raise RuntimeError(f"empty imitation episode on seed {seed}")
        counts = [inputs["mask"].shape[1] for _, inputs, _ in episode]
        archive = {
            key: np.concatenate([inputs[key][0] for _, inputs, _ in episode])
            if key in CANDIDATE_INPUTS
            else np.concatenate([inputs[key] for _, inputs, _ in episode])
            for key in INPUT_SPECS
        }
        archive.update(
            {
                key: np.concatenate([labels[key] for _, _, labels in episode])
                for key in episode[0][2]
            }
        )
        np.savez_compressed(
            directory / f"seed{seed}.npz",
            **archive,
            lock=np.array([lock for lock, _, _ in episode]),
            candidate_offsets=np.cumsum([0, *counts]),
        )
        rows.extend((inputs, labels) for _, inputs, labels in episode)
    widths = [inputs["mask"].shape[1] for inputs, _ in rows]
    return rows, dict(
        seeds=list(seeds),
        roots=len(rows),
        candidates=sum(widths),
        max_candidates=max(widths),
        action_reasons=dict(reasons),
        exact_keys_matched=agreement,
        mean_played_minus_teacher_board_cost=cost_delta / len(rows),
    )


def _batch(rows):
    width = max(inputs["mask"].shape[1] for inputs, _ in rows)
    inputs = {}
    for key, (shape, dtype) in INPUT_SPECS.items():
        if key in CANDIDATE_INPUTS:
            values = np.zeros((len(rows), width, *shape[2:]), dtype=dtype)
            for i, (root, _) in enumerate(rows):
                values[i, : root[key].shape[1]] = root[key][0]
        else:
            values = np.concatenate([root[key] for root, _ in rows]).astype(
                dtype, copy=False
            )
        inputs[key] = values
    targets = np.concatenate([labels["imitation_target"] for _, labels in rows])
    return inputs, {"imitation_target": targets}


def _fit(step, rows, epochs, batch_size, rng):
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(rows))
        sums = Counter()
        for i in range(0, len(rows), batch_size):
            batch = [rows[j] for j in order[i : i + batch_size]]
            for name, value in step(*_batch(batch)).items():
                sums[name] += float(value) * len(batch)
        history.append({name: total / len(rows) for name, total in sums.items()})
    return history


def imitate(args):
    import tensorflow as tf

    from .model import build_model, export_numpy, save_checkpoint

    output = args.output
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_model(ranking=True)
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    step = make_imitation_train_step(model, optimizer)
    law = PressureLaw()
    teacher_seeds = range(args.seed, args.seed + args.episodes)
    learner_seeds = range(teacher_seeds.stop, teacher_seeds.stop + args.episodes)
    with TemporaryDirectory(prefix=".imitation-", dir=output.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        examples = bundle / "examples"
        examples.mkdir(parents=True)
        print("Collecting fallback games", file=sys.stderr, flush=True)
        rows, teacher = _collect(Controller(), teacher_seeds, args.steps, examples)
        print(f"Fitting {len(rows)} fallback roots", file=sys.stderr, flush=True)
        teacher["epochs"] = _fit(step, rows, args.epochs, args.batch_size, rng)
        first = bundle / "collector.npz"
        prov = Provenance(FALLBACK_POLICY, law.name)
        snapshot = export_numpy(first, model, prov)
        print("Relabeling frozen learner games", file=sys.stderr, flush=True)
        with InferenceWorker(first) as worker:
            new_rows, learner = _collect(
                Controller(worker), learner_seeds, args.steps, examples
            )
        rows.extend(new_rows)
        print(f"Fitting {len(rows)} aggregated roots", file=sys.stderr, flush=True)
        learner["epochs"] = _fit(step, rows, args.epochs, args.batch_size, rng)
        continuation = f"{FALLBACK_POLICY}+learner/{snapshot.fingerprint}"
        prov = Provenance(continuation, law.name)
        save_checkpoint(bundle / "training.npz", model, optimizer, prov)
        final = export_numpy(bundle / "player.npz", model, prov)
        data = dict(
            weights=final.fingerprint,
            continuation=continuation,
            law=law.name,
            rules=RULES,
            observation=OBSERVATION,
            gate=GATE,
            method=IMITATION_METHOD,
            training_sources=[],
            training_seeds=[*teacher_seeds, *learner_seeds],
            init_seed=args.seed,
            steps_per_episode=args.steps,
            epochs_per_stage=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            teacher=teacher,
            learner=learner,
            collector_weights=snapshot.fingerprint,
            optimizer_steps=int(optimizer.iterations.numpy()),
        )
        save_json(bundle / "run.json", data)
        read_bundle(bundle)
        bundle.rename(output)
    return dict(bundle=str(output), **data)


def review(args):
    from .imitation_review import review_imitation

    checkpoint = args.checkpoint
    data = read_bundle(checkpoint)
    if not read_manifest(checkpoint / "player.npz").ranking:
        raise ValueError("paired imitation review requires a ranking checkpoint")
    with ExitStack() as stack:
        policy = open_controller(stack, checkpoint, law=PressureLaw())
        report = review_imitation(
            policy,
            seeds=range(args.seed, args.seed + args.episodes),
            locks=args.steps,
            training_seeds=data["training_seeds"],
        )
    return dict(weights=data["weights"], **report)
