"""Collect student states, label with native preview ranks, and fit the attention policy."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from fit_pairs import CAPACITY, INPUTS, SPECS, batches, publish_checkpoint, split_groups
from native_preview import WEIGHTS, native_preview, parse_profile
from offline_frontier import native_modules
from qtris.data.placement_features import encode_placement_features


ROOT_FORMAT = "qtris-native-preview-rollin-v1"
LABEL_FORMAT = "qtris-native-preview-class-rank-v1"
FLOOR = -1e19


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def checkpoint_fingerprint(prefix):
    prefix = Path(prefix)
    files = sorted(prefix.parent.glob(prefix.name + ".data-*"))
    if not files:
        raise ValueError(f"No checkpoint shards at {prefix}")
    files.extend(Path(str(prefix) + suffix) for suffix in (".index", ".objective.json"))
    return {file.name: digest(file) for file in sorted(files) if file.is_file()}


def write_data(path, arrays, audit):
    report = path.with_suffix(".json")
    if path.suffix != ".npz" or path.exists() or report.exists():
        raise ValueError("Expected a fresh NPZ path and audit sidecar")
    with path.open("xb") as output:
        np.savez_compressed(output, **arrays)
    audit["sha256"] = digest(path)
    report.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


def read_data(path, expected):
    audit = json.loads(path.with_suffix(".json").read_text())
    if audit.get("format") != expected or audit.get("sha256") != digest(path):
        raise ValueError(f"Dataset and audit do not match at {path}")
    with np.load(path, allow_pickle=False) as source:
        return {name: source[name] for name in source.files}, audit


def collect(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from branches import Rollouts, reset
    from qtris.training.attack_risk import resolve_checkpoint

    prefix = resolve_checkpoint(args.checkpoint.resolve())
    player = Rollouts(prefix)
    seeds = list(range(args.seed, args.seed + args.games))
    worlds = [reset(seed, args.steps) for seed in seeds]
    rows = []
    for lock in range(args.steps):
        live = [i for i, world in enumerate(worlds) if not world.died]
        if not live:
            break
        current = [worlds[i] for i in live]
        batch, moves = player.decide(current)
        for i, world, move in zip(live, current, moves, strict=True):
            if lock % args.stride == 0:
                rows.append(
                    (
                        world.board.copy(),
                        world.pieces.copy(),
                        world.bank,
                        world.combo,
                        seeds[i],
                        lock,
                        batch.moves[move].copy(),
                        batch.keys[move].copy(),
                    )
                )
            world.play(batch, move)
    schema = {
        "boards": np.uint16,
        "pieces": np.int64,
        "bank": np.int32,
        "combo": np.int32,
        "seed": np.int64,
        "lock": np.int32,
        "student": np.int8,
        "student_keys": np.int8,
    }
    arrays = {
        name: np.asarray(values, dtype=schema[name])
        for name, values in zip(schema, zip(*rows, strict=True), strict=True)
    }
    audit = dict(
        format=ROOT_FORMAT,
        checkpoint=prefix,
        checkpoint_sha256=checkpoint_fingerprint(prefix),
        origin="Frozen student roll-in from reset on independent seeded zero-garbage games",
        collect_seeds=seeds,
        steps=args.steps,
        stride=args.stride,
        roots=len(rows),
        games=[
            dict(seed=seed, **world.summary())
            for seed, world in zip(seeds, worlds, strict=True)
        ],
    )
    write_data(args.output, arrays, audit)
    print(
        f"Captured {len(rows)} student-visited roots from {len(seeds)} games",
        flush=True,
    )


def classes(batch, bank):
    post_bank, _, _, _, died = batch.effects.T
    ids = np.full(CAPACITY, -1, dtype=np.int32)
    fingerprints = {}
    reps = []
    for i in np.flatnonzero((died == 0) & (post_bank >= bank)):
        key = (
            batch.boards[i].tobytes(),
            batch.next_pieces[i].tobytes(),
            batch.effects[i].tobytes(),
        )
        if key not in fingerprints:
            fingerprints[key] = len(reps)
            reps.append(i)
        ids[i] = fingerprints[key]
    return ids, np.asarray(reps, dtype=np.intp)


def native_scores(scorer, board, pieces, bank, combo, roots, depth, width, weights):
    scores = np.full(len(roots), -np.inf, dtype=np.float32)
    reached = scorer(
        board,
        int(pieces[0]),
        int(pieces[1]),
        pieces[2:],
        bank,
        combo,
        50,
        np.ascontiguousarray(roots.ravel(), dtype=np.int32),
        len(roots),
        depth,
        width,
        -1.0,
        scores,
        weights,
    )
    if reached != depth:
        scores.fill(-np.inf)
    scores[~np.isfinite(scores) | (scores < FLOOR)] = -np.inf
    return scores


def pack_root(board, pieces, bank, combo, moves):
    occupancy = ((board[-24:, None] >> np.arange(10)) & 1).astype(np.float32)[..., None]
    placements = np.zeros((CAPACITY, 18), dtype=np.float32)
    for i, (swap, rotation, col, row, spin) in enumerate(moves):
        piece = (pieces[1] or pieces[2]) if swap else pieces[0]
        placements[i] = encode_placement_features(
            piece, rotation, col, row, spin, swap, 39
        )
    return dict(
        board=occupancy,
        pieces=pieces.astype(np.int64),
        state=np.asarray([bank, combo, 0], dtype=np.float32),
        placements=placements,
        mask=np.arange(CAPACITY) < len(moves),
    )


def label_root(engine, scorer, root, args, weights, counts):
    board, pieces = root["boards"], root["pieces"].astype(np.int32)
    bank, combo = int(root["bank"]), int(root["combo"])
    batch = engine.enumerate(board[None, :], pieces[None, :], [bank], [combo])
    if len(batch.moves) > CAPACITY:
        counts["capacity"] += 1
        return None
    match = np.flatnonzero(
        np.all(batch.moves == root["student"], axis=1)
        & np.all(batch.keys == root["student_keys"], axis=1)
    )
    if len(match) != 1:
        raise ValueError(
            "Saved student action does not round-trip to the exact candidate set"
        )
    ids, reps = classes(batch, bank)
    student = int(ids[match[0]])
    if student < 0 or len(reps) < 2:
        counts["forced_or_no_distinct_keep"] += 1
        return None
    joint = native_scores(
        scorer,
        board,
        pieces,
        bank,
        combo,
        batch.moves[reps],
        args.depth,
        args.width,
        weights,
    )
    order = np.argsort(-joint, kind="stable")
    proposed = [int(i) for i in order if np.isfinite(joint[i]) and i != student][
        : args.proposals
    ]
    if not proposed:
        counts["no_distinct_full_depth_proposal"] += 1
        return None

    verified = np.full(CAPACITY, -np.inf, dtype=np.float32)
    for group in [student, *proposed]:
        verified[group] = native_scores(
            scorer,
            board,
            pieces,
            bank,
            combo,
            batch.moves[reps[group : group + 1]],
            args.depth,
            args.compare_width,
            weights,
        )[0]
    ranked = np.isfinite(verified)
    if ranked.sum() < 2 or not ranked[student]:
        counts["unverified_student_comparison"] += 1
        return None
    best = int(verified.argmax())
    wins = verified[best] > verified[student]
    counts["teacher_prefers_alternative"] += bool(wins)
    if args.disagreements_only and not wins:
        counts["filtered_agreement"] += 1
        return None

    row = pack_root(board, pieces, bank, combo, batch.moves)
    row.update(
        class_ids=ids,
        ranked=ranked,
        scores=np.where(ranked, verified, 0),
        group=int(root["seed"]),
        lock=int(root["lock"]),
        student_class=student,
    )
    evidence = dict(
        seed=int(root["seed"]),
        lock=int(root["lock"]),
        student_class=student,
        student_move=root["student"].tolist(),
        teacher_top_class=best,
        scores=[
            dict(
                class_id=int(i),
                descriptor=batch.moves[reps[i]].tolist(),
                keys=batch.keys[reps[i]].tolist(),
                score=float(verified[i]),
            )
            for i in np.flatnonzero(ranked)
        ],
    )
    return row, evidence


def label(args):
    roots, source = read_data(args.roots, ROOT_FORMAT)
    if set(roots) != {
        "boards",
        "pieces",
        "bank",
        "combo",
        "seed",
        "lock",
        "student",
        "student_keys",
    }:
        raise ValueError("Invalid student roll-in schema")
    if not np.isin(roots["seed"], source["collect_seeds"]).all():
        raise ValueError("Roll-in contains seeds outside its audit")
    roller, _ = native_modules()
    engine = roller(max_holes=50)
    _, scorer = native_preview()
    name, profile = args.profile
    weights = np.asarray(list(profile.values()), dtype=np.float32)
    indices = np.arange(len(roots["boards"]))
    if args.max_roots and args.max_roots < len(indices):
        indices = np.linspace(0, len(indices) - 1, args.max_roots, dtype=np.intp)
    counts, records, evidence = Counter(), [], []
    start = perf_counter()
    for i in indices:
        counts["queried"] += 1
        case = label_root(
            engine,
            scorer,
            {field: roots[field][i] for field in roots},
            args,
            weights,
            counts,
        )
        if case is not None:
            row, audit = case
            records.append(row)
            evidence.append(audit)
        if counts["queried"] % 32 == 0:
            print(counts["queried"], "roots", len(records), "ranked labels", flush=True)
    if not records:
        raise ValueError(
            f"No verified signed comparisons were available: {dict(counts)}"
        )
    arrays = {name: np.asarray([row[name] for row in records]) for name in records[0]}
    directory = Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv"
    write_data(
        args.output,
        arrays,
        dict(
            format=LABEL_FORMAT,
            rollin=str(args.roots),
            rollin_sha256=source["sha256"],
            rollin_checkpoint=source["checkpoint"],
            rollin_checkpoint_sha256=source["checkpoint_sha256"],
            collect_seeds=source["collect_seeds"],
            label_origin="Native equal-width full-depth scores on exact public successors",
            native_sha256=digest(next(directory.glob("b2b_search*.so"))),
            profile=name,
            weights=profile,
            depth=args.depth,
            proposal_width=args.width,
            compare_width=args.compare_width,
            selected_for_labeling=counts["queried"],
            labeled=len(records),
            coverage=dict(counts),
            disagreements_only=args.disagreements_only,
            seconds=perf_counter() - start,
            evidence=evidence,
        ),
    )


def load_training(paths):
    data, audits = zip(*(read_data(path, LABEL_FORMAT) for path in paths), strict=True)
    merged = {
        name: np.concatenate([source[name] for source in data]) for name in data[0]
    }
    total = len(merged["group"])
    for field in INPUTS:
        shape, dtype = SPECS[field]
        if merged[field].shape != (total, *shape) or merged[field].dtype != dtype:
            raise ValueError(f"Invalid fitted attention input {field}")
    ids, known, scores = (merged[name] for name in ("class_ids", "ranked", "scores"))
    if any(value.shape != (total, CAPACITY) for value in (ids, known, scores)):
        raise ValueError("Invalid class label shape")
    live = ids >= 0
    if (
        ids.dtype != np.int32
        or known.dtype != np.bool_
        or scores.dtype != np.float32
        or np.any(ids < -1)
        or np.any(ids >= CAPACITY)
        or np.any(live & ~merged["mask"])
        or not all(np.isfinite(merged[name]).all() for name in (*INPUTS, "scores"))
    ):
        raise ValueError("Invalid native rank labels or attention inputs")
    match = np.zeros_like(known)
    row, slot = np.nonzero(live)
    match[row, ids[row, slot]] = True
    if np.any(known & ~match) or np.any(known.sum(axis=1) < 2):
        raise ValueError("Ranked classes must be executable, admitted and finite")
    profiles = {
        (
            tuple(sorted(row["weights"].items())),
            row["depth"],
            row["proposal_width"],
            row["compare_width"],
            row["native_sha256"],
        )
        for row in audits
    }
    if len(profiles) != 1:
        raise ValueError(
            "Aggregate only labels from the same teacher profile and native binary"
        )
    return merged, audits


def fit_network(
    tf, network, data, train, args, rng, *, score_top_only=False, risk_audit=None
):
    variables = list(network.score_top.trainable_variables)
    if not score_top_only:
        variables = network.score_trunk.trainable_variables + variables
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)

    @tf.function(reduce_retracing=True)
    def representation(board, pieces, state, placements):
        piece, board, _ = network.process_obs((board, pieces, state), training=False)
        context = tf.concat([board, piece], axis=1)
        decoded = network.move_encoder(placements, training=False)
        for layer in network.cand_decoder_layers:
            decoded, _ = layer([context, decoded], training=False)
        return decoded

    def scores(decoded, class_ids):
        logits = tf.squeeze(
            network.score_top(
                network.score_trunk(decoded, training=False), training=False
            ),
            -1,
        )
        offsets = CAPACITY * tf.range(tf.shape(logits)[0])[:, None]
        segments = tf.maximum(class_ids, 0) + offsets
        masked = tf.where(class_ids >= 0, logits, -1e9)
        maxima = tf.math.unsorted_segment_max(
            tf.reshape(masked, [-1]), tf.reshape(segments, [-1]), tf.size(logits)
        )
        return tf.reshape(maxima, tf.shape(logits))

    rows = np.arange(len(data["group"]))
    decoded = np.concatenate(
        [
            representation(*(data[key][part] for key in INPUTS[:-1])).numpy()
            for part in batches(rows, args.batch_size)
        ]
    )
    ids = data["class_ids"].astype(np.int32)

    def current_logits():
        return np.concatenate(
            [
                scores(decoded[part], ids[part]).numpy()
                for part in batches(rows, args.batch_size)
            ]
        )

    original = current_logits()

    def original_hazards():
        return np.concatenate(
            [
                network.risk_top(
                    network.score_trunk(decoded[part], training=False)
                ).numpy()
                for part in batches(rows, args.batch_size)
            ]
        )

    targets = (
        original_hazards()
        if risk_audit is not None
        else np.zeros((len(rows), 0), np.float32)
    )

    @tf.function(reduce_retracing=True)
    def update(features, class_ids, anchor, teacher, ranked, hazard_target):
        with tf.GradientTape() as tape:
            logits = scores(features, class_ids)
            desired = tf.nn.softmax(tf.where(ranked, teacher / args.temperature, -1e9))
            prediction = tf.nn.log_softmax(tf.where(ranked, logits, -1e9))
            rank_loss = -tf.reduce_mean(tf.reduce_sum(desired * prediction, axis=1))
            prior = tf.nn.log_softmax(anchor)
            current = tf.nn.log_softmax(logits)
            kl = tf.reduce_mean(
                tf.reduce_sum(tf.exp(prior) * (prior - current), axis=1)
            )
            loss = rank_loss + args.kl_weight * kl
            if risk_audit is not None:
                hazards = network.risk_top(
                    network.score_trunk(features, training=False)
                )
                error = tf.reduce_mean(tf.square(hazards - hazard_target), axis=-1)
                loss += args.hazard_weight * tf.reduce_mean(
                    tf.boolean_mask(error, class_ids >= 0)
                )
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))

    for _ in range(args.epochs):
        for part in batches(rng.permutation(train), args.batch_size):
            update(
                decoded[part],
                ids[part],
                original[part],
                data["scores"][part],
                data["ranked"][part],
                targets[part],
            )
    if risk_audit is not None:

        def risk24(hazards):
            return -np.expm1(-np.logaddexp(0, hazards).sum(axis=-1))

        valid = (data["split"] == risk_audit.pop("validation_split"))[:, None] & (
            ids >= 0
        )
        old, new = risk24(targets)[valid], risk24(original_hazards())[valid]
        risk_audit.update(
            validation_slots=len(old),
            mean_absolute_change=float(np.abs(old - new).mean()),
            max_absolute_change=float(np.abs(old - new).max()),
            gate_crossings=int(np.count_nonzero((old <= 0.1) != (new <= 0.1))),
        )
    return original, current_logits(), int(optimizer.iterations.numpy())


def ranking_metrics(data, rows, logits):
    known = data["ranked"][rows]
    target = np.where(known, data["scores"][rows], -np.inf)
    best = target == target.max(axis=1, keepdims=True)
    restricted = np.where(known, logits[rows], -np.inf)
    order = np.argsort(-restricted, axis=1)
    ranks = np.take_along_axis(best, order, axis=1).argmax(axis=1) + 1
    return dict(
        roots=len(rows),
        top_agreement=float(np.mean(ranks == 1)),
        mean_top_reciprocal_rank=float(np.mean(1 / ranks)),
        full_policy_top_verified=float(
            best[np.arange(len(rows)), logits[rows].argmax(axis=1)].mean()
        ),
    )


def fit(args):
    if args.output.exists():
        raise ValueError("Output checkpoint must be fresh")
    data, audits = load_training(args.dataset)
    collect_seeds = sorted(
        {seed for audit in audits for seed in audit["collect_seeds"]}
    )
    if set(collect_seeds) & set(
        range(args.eval_seed, args.eval_seed + args.eval_games)
    ):
        raise ValueError("Reserved held-out game seeds appear in the student roll-in")
    rng = np.random.default_rng(args.seed)
    train, test = split_groups(data["group"], np.ones(len(data["group"])), None, rng)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import resolve_checkpoint

    prefix = resolve_checkpoint(args.checkpoint.resolve())
    network, _, scale = load_placement_checkpoint(prefix, sims=0)
    original, updated, steps = fit_network(tf, network, data, train, args, rng)
    report = dict(
        method=LABEL_FORMAT,
        source=prefix,
        source_sha256=checkpoint_fingerprint(prefix),
        datasets=[
            dict(path=str(path), sha256=audit["sha256"])
            for path, audit in zip(args.dataset, audits, strict=True)
        ],
        collect_seeds=collect_seeds,
        eval_seed=args.eval_seed,
        eval_games=args.eval_games,
        optimizer_steps=steps,
        settings=dict(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            kl_weight=args.kl_weight,
            temperature=args.temperature,
            seed=args.seed,
        ),
        folds={
            name: dict(
                groups=np.unique(data["group"][rows]).tolist(),
                before=ranking_metrics(data, rows, original),
                after=ranking_metrics(data, rows, updated),
            )
            for name, rows in (("train", train), ("validation", test))
        },
    )
    publish_checkpoint(tf, network, prefix, scale, args.output.resolve(), report)
    print(json.dumps(report, indent=2, allow_nan=False))


def evaluate(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from contextlib import ExitStack
    from qtris.survival.experiment import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.legacy_attention import open_legacy_controllers

    metadata = json.loads((args.student / "paired_fit.json").read_text())
    if metadata.get("method") != LABEL_FORMAT:
        raise ValueError("Expected a checkpoint produced by this distillation tool")
    seeds = list(range(args.seed, args.seed + args.games))
    if set(seeds) & set(metadata["collect_seeds"]):
        raise ValueError("Evaluation includes games used for distillation")
    with ExitStack() as stack:
        players, checkpoints = open_legacy_controllers(stack, args.parent, args.student)
        if checkpoint_fingerprint(checkpoints[0]) != metadata["source_sha256"]:
            raise ValueError(
                "Held-out comparator differs from the fitted parent checkpoint"
            )
        rows = {}
        for name, player in zip(("parent", "student"), players, strict=True):
            episodes = [
                dict(
                    seed=seed,
                    **run_episode(
                        player, MatchedEnv(seed, PressureLaw(), args.steps), args.steps
                    ),
                )
                for seed in seeds
            ]
            locks = sum(row["locks"] for row in episodes)
            interrupted = sum(
                row["cashable_terminal_surge_potential"] is None for row in episodes
            )
            credit = sum(
                row["realized_attack"] + (row["cashable_terminal_surge_potential"] or 0)
                for row in episodes
            )
            rows[name] = dict(
                episodes=episodes,
                interrupted=interrupted,
                completed=sum(
                    row["locks"] == args.steps and not row["own_death"]
                    for row in episodes
                ),
                breaks=sum(row["breaks"] for row in episodes),
                deadline_misses=sum(
                    t > 100 for row in episodes for t in row["timings"]
                ),
                pooled_app=credit / locks if locks and not interrupted else None,
            )
    with args.output.open("x") as output:
        json.dump(
            dict(seeds=seeds, cap=args.steps, **rows), output, indent=2, allow_nan=False
        )


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("collect")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=44000)
    p.add_argument("--games", type=positive, default=12)
    p.add_argument("--steps", type=positive, default=192)
    p.add_argument("--stride", type=positive, default=4)
    p = commands.add_parser("label")
    p.add_argument("roots", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--profile", type=parse_profile, default=("baseline", WEIGHTS))
    p.add_argument("--depth", type=int, choices=range(1, 6), default=5)
    p.add_argument(
        "--width", type=int, choices=range(1, 129), default=16, metavar="1–128"
    )
    p.add_argument(
        "--compare-width", type=int, choices=range(1, 129), default=8, metavar="1–128"
    )
    p.add_argument("--proposals", type=positive, default=3)
    p.add_argument("--max-roots", type=positive)
    p.add_argument("--disagreements-only", action="store_true")
    p = commands.add_parser("fit")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--dataset", type=Path, action="append", required=True)
    p.add_argument("--seed", type=int, default=31000)
    p.add_argument("--epochs", type=positive, default=3)
    p.add_argument("--batch-size", type=positive, default=16)
    p.add_argument("--learning-rate", type=float, default=0.0003)
    p.add_argument("--temperature", type=float, default=12)
    p.add_argument("--kl-weight", type=float, default=2)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--eval-seed", type=int, default=46000)
    p.add_argument("--eval-games", type=positive, default=8)
    p = commands.add_parser("evaluate")
    p.add_argument("parent", type=Path)
    p.add_argument("student", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=46000)
    p.add_argument("--games", type=positive, default=8)
    p.add_argument("--steps", type=positive, default=384)
    args = parser.parse_args()
    if args.command == "fit" and not all(
        0 < x < np.inf for x in (args.temperature, args.learning_rate, args.kl_weight)
    ):
        parser.error("Fit coefficients must be positive and finite")
    if getattr(args, "seed", 0) < 0 or getattr(args, "eval_seed", 0) < 0:
        parser.error("Seed must be nonnegative")
    {"collect": collect, "label": label, "fit": fit, "evaluate": evaluate}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
