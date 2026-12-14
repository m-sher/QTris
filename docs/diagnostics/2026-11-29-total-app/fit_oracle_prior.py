"""Distill verified full-stream PC cycles into a public placement attention prior."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from distill_preview import classes, digest, fit_network, pack_root, ranking_metrics
from fit_pairs import CAPACITY, publish_checkpoint
from offline_frontier import native_modules
from pc_patterns.chain_audit import PIECES, audit
from public_mcts_labels import candidate_class, canonical


def samples(engine, game, counts):
    audit(game)
    raw = [PIECES.index(x) for x in game["raw"]]
    board, bank, combo, draw, hold = [0] * 40, -1, -1, 0, 0
    for segment in game["segments"]:
        for phase, step in enumerate(segment["steps"]):
            pieces = np.asarray([raw[draw], hold, *raw[draw + 1 : draw + 6]], np.int32)
            encoded_board = np.asarray(board, np.uint16)
            candidate = engine.enumerate([board], [pieces], [bank], [combo])
            keys = canonical(step["keys"])
            swap = keys[0] == 1
            draw += 1 + int(swap and not hold)
            if swap:
                hold = int(pieces[0])
            after = [raw[draw], hold, *raw[draw + 1 : draw + 6]]
            if len(candidate.moves) <= CAPACITY:
                ids, reps = classes(candidate, bank)
                selected, method = candidate_class(
                    candidate,
                    ids,
                    {canonical(k): i for i, k in enumerate(candidate.keys)},
                    keys,
                    step["effect"],
                    step["after"],
                    hold,
                    after,
                )
                if selected < 0:
                    raise ValueError(
                        f"Unmapped teacher at seed {game['seed']} lock {segment['lock'] - segment['locks'] + phase + 1}"
                    )
                counts[method] += 1
                ranked = np.arange(CAPACITY) < len(reps)
                scores = np.full(CAPACITY, -1e4, np.float32)
                scores[selected] = 0
                yield dict(
                    **pack_root(encoded_board, pieces, bank, combo, candidate.moves),
                    group=game["seed"],
                    phase=phase,
                    class_ids=ids,
                    ranked=ranked,
                    scores=scores,
                )
            else:
                counts["over_capacity"] += 1
            board = step["after"]
            bank, combo = step["effect"][:2]


def collect(args):
    if args.dataset.exists():
        raise ValueError("Choose a fresh dataset path")
    cohort = json.loads(args.cohort.read_text())
    outcomes = cohort["outcomes"]
    if len(outcomes) != cohort["settings"]["games"] or len(
        set(r["seed"] for r in outcomes)
    ) != len(outcomes):
        raise ValueError("Incomplete cohort")
    games = [
        r
        for r in map(json.loads, args.source.read_text().splitlines())
        if "segments" in r
    ]
    if {r["seed"] for r in games} != {
        r["seed"] for r in outcomes if r["target_at_cap"]
    }:
        raise ValueError("Expert actions differ from the qualifying cohort")
    counts = Counter()
    engine = native_modules()[0]()
    rows = [r for g in games for r in samples(engine, g, counts)]
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(args.dataset, **arrays)
    manifest = dict(
        dataset_sha256=digest(args.dataset),
        oracle_sha256=digest(args.source),
        all_seeds_sha256=digest(args.cohort),
        rows=len(rows),
        cohort=len(outcomes),
        teachers=len(games),
        counts=counts,
        visibility="Teacher used full stream; inputs use board, hold, active, five previews and public counters.",
    )
    args.dataset.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


def fit(args):
    import tensorflow as tf
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.training.attack_risk import resolve_checkpoint

    audit = json.loads(args.dataset.with_suffix(".json").read_text())
    if audit["dataset_sha256"] != digest(args.dataset) or args.output.exists():
        raise ValueError("Expected the original dataset and a fresh checkpoint path")
    with np.load(args.dataset) as archive:
        data = dict(archive)
    train = np.flatnonzero(data["group"] % 4 != 0)
    valid = np.flatnonzero(data["group"] % 4 == 0)
    if not len(valid) or not len(train):
        raise ValueError("Expected nonempty seed-disjoint folds")
    prefix = resolve_checkpoint(args.parent.resolve())
    net, _, scale = load_placement_checkpoint(prefix, sims=0)
    variables = {id(w) for w in net.score_top.trainable_variables}
    fixed = [(w, w.numpy().copy()) for w in net.weights if id(w) not in variables]
    baseline, fitted, steps = fit_network(
        tf, net, data, train, args, np.random.default_rng(361200), score_top_only=True
    )
    for w, original in fixed:
        np.testing.assert_array_equal(w.numpy(), original)
    groups = {
        "train": train,
        "validation": valid,
        "early_validation": valid[data["phase"][valid] < 4],
        "late_validation": valid[data["phase"][valid] >= 4],
    }
    metrics = {
        name: {
            side: ranking_metrics(data, idx, logits)
            for side, logits in [("base", baseline), ("fit", fitted)]
        }
        for name, idx in groups.items()
    }
    report = dict(
        method="full-stream oracle supervised final policy projection",
        dataset=audit,
        train_seeds=np.unique(data["group"][train]).tolist(),
        validation_seeds=np.unique(data["group"][valid]).tolist(),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        kl_weight=args.kl_weight,
        optimizer_steps=steps,
        metrics=metrics,
    )
    publish_checkpoint(tf, net, prefix, scale, args.output.resolve(), report)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    for name in ("source", "cohort", "dataset"):
        c.add_argument(name, type=Path)
    f = sub.add_parser("fit")
    for name in ("dataset", "parent", "output"):
        f.add_argument(name, type=Path)
    f.add_argument("--epochs", type=int, default=5)
    f.add_argument("--learning-rate", type=float, default=0.001)
    f.add_argument("--kl-weight", type=float, default=0.35)
    f.add_argument("--temperature", type=float, default=1)
    f.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    (collect if args.command == "collect" else fit)(args)
