"""Verify live fork credit labels, fit splits, and the archived output tensors."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify_attention_fallback_fit import digest, fingerprints, variables


LEGACY = "fork_action_labels01.json"
FROZEN = "deployed_fork_live32_01.json"


def verify_live_labels(path):
    report = json.loads(path.read_bytes())
    if report["horizon"] != 32:
        raise ValueError("Expected 32-lock fork evidence")
    labels = defaultdict(dict)
    for pair in report["forks"]:
        key = (pair["seed"], pair["lock"])
        trial = pair["trial"]
        arms = pair["arms"]
        names = (
            ("actual", "alternative")
            if "actual" in arms
            else ("selected", "paired_fit")
        )
        score = []
        for name in names:
            branch = arms[name]
            trace = branch["trajectory"]
            if len(trace) != 32 or any(
                branch["live"][field]
                for field in ("breaks", "own_death", "censored", "misses")
            ):
                raise ValueError("Expected audited uninterrupted H32 live forks")
            realized = sum(event["effect"][3] for event in trace)
            bank, _, _, _, died = trace[-1]["effect"]
            cells = sum(row.bit_count() for row in trace[-1]["board"])
            if died or bank < 4:
                raise ValueError("Terminal bank was not payable")
            score.append(10 * (realized + bank) + 3 * cells)
        if trial in labels[key]:
            raise ValueError("Repeated trial")
        labels[key][trial] = score[1] - score[0]
    if any(sorted(rows) != list(range(report["tails"])) for rows in labels.values()):
        raise ValueError("One or more fork trials were missing")
    return {key: [v[i] for i in sorted(v)] for key, v in labels.items()}


def compare(parent, candidate):
    original, trained = map(variables, (parent, candidate))
    if original.keys() != trained.keys() or any(
        original[k][0] != trained[k][0] for k in original
    ):
        raise ValueError("Model tensor inventory differs")
    altered = [k for k in original if original[k][1] != trained[k][1]]
    if altered != ["model/score_top/kernel"]:
        raise ValueError("More than the single policy projection changed")
    k = altered[0]
    left, right = (np.frombuffer(v[k][1], dtype="<f4") for v in (original, trained))
    if not np.isfinite(right).all():
        raise ValueError("Trained projection has nonfinite coefficients")
    return {
        "model_tensors": len(original),
        "unchanged_tensors": len(original) - 1,
        "changed_tensor": k,
        "changed_entries": int(np.count_nonzero(left != right)),
        "total_entries": len(right),
        "max_abs_change": float(np.max(np.abs(left - right))),
    }


def verify(dataset, pair_path, parent, vote, weighted):
    inputs = json.loads(pair_path.read_bytes())
    manifest = json.loads(dataset.with_suffix(".json").read_bytes())
    label_hash, data_hash = digest(pair_path), digest(dataset)
    if data_hash != inputs["dataset_sha256"] or data_hash != manifest["sha256"]:
        raise ValueError("The combined input dataset hash differs")
    training, validation = (set(inputs[k]) for k in ("train_seeds", "validation_seeds"))
    if training & validation:
        raise ValueError("Training and validation seeds overlap")
    source_labels = {}
    for provenance in manifest["sources"]:
        if "file" not in provenance:
            continue
        src = pair_path.with_name(provenance["file"])
        if digest(src) != provenance["sha256"]:
            raise ValueError("Live source differs from the dataset manifest")
        source_labels[src.name] = verify_live_labels(src)
    if digest(pair_path.with_name(LEGACY)) != manifest["base_pairs_sha"]:
        raise ValueError("Legacy pair labels differ")
    legacy = json.loads(pair_path.with_name(LEGACY).read_bytes())
    legacy_keys = {
        (r["seed"], r["lock"], r["left"], r["right"]): r["tenths"]
        for r in legacy["pairs"]
    }
    origins = defaultdict(Counter)
    found = defaultdict(set)
    with np.load(dataset, allow_pickle=False) as packed:
        if len(inputs["pairs"]) != len(packed["group"]):
            raise ValueError("Pair labels do not cover the input rows")
        for i, pair in enumerate(inputs["pairs"]):
            seed, lock = pair["seed"], pair["lock"]
            left, right = pair["left"], pair["right"]
            origin = pair["origin"]
            if (
                pair["row"] != i
                or seed != packed["group"][i]
                or lock != packed["lock"][i]
                or left == right
                or min(left, right) < 0
                or not {left, right} <= set(packed["class_ids"][i])
            ):
                raise ValueError("Stored action classes or root identifiers disagree")
            key = (seed, lock, left, right) if origin == LEGACY else (seed, lock)
            targets = legacy_keys if origin == LEGACY else source_labels[origin]
            if pair["tenths"] != targets[key] or key in found[origin]:
                raise ValueError("Signed material-adjusted credit differs from replay")
            found[origin].add(key)
            if seed not in training | validation:
                raise ValueError("Pair seed missing from the registered split")
            origins[origin]["train" if seed in training else "validation"] += 1
    if found[LEGACY] != set(legacy_keys) or any(
        found[name] != set(rows) for name, rows in source_labels.items()
    ):
        raise ValueError("Missing already-audited fork labels")

    frozen_seeds = {seed for seed, _ in source_labels[FROZEN]}
    validation_rank = sorted(
        frozen_seeds,
        key=lambda seed: sha256(f"qtris-live-fork-validation/{seed}".encode()).digest(),
    )
    if frozen_seeds & validation != set(validation_rank[:2]):
        raise ValueError(
            "Deployed validation groups differ from the preregistered split"
        )

    parent_identity = fingerprints(parent)
    settings = dict(
        gpu="/job:localhost/replica:0/task:0/device:GPU:0",
        optimizer_steps=96,
        batch=16,
        learning_rate=0.002,
        seed=20261202,
        balanced_training_sources=True,
    )
    models = {}
    for role, directory in (("vote", vote), ("weighted", weighted)):
        fit_path = directory / "paired_fit.json"
        fit = json.loads(fit_path.read_bytes())
        if (
            any(fit[k] != v for k, v in settings.items())
            or fit["source_sha256"] != parent_identity
            or fit["labels_sha256"] != label_hash
            or fit["credit_weighted"] != (role == "weighted")
            or set(fit["train_seeds"]) != training
            or set(fit["validation_seeds"]) != validation
        ):
            raise ValueError("Training configuration or provenance disagrees")
        checkpoint = directory / "ckpt-1"
        model = fingerprints(checkpoint)
        if model["ckpt-1.objective.json"] != parent_identity["ckpt-1.objective.json"]:
            raise ValueError("Checkpoint objective changed")
        audit = compare(parent, checkpoint)
        if audit["max_abs_change"] != fit["max_kernel_change"]:
            raise ValueError("Learned parameter drift differs from the fit receipt")
        models[role] = dict(checkpoint=model, fit_sha256=digest(fit_path), **audit)
    return dict(
        dataset_sha256=data_hash,
        labels_sha256=label_hash,
        parent=parent_identity,
        training_config=settings,
        source_counts=origins,
        train_seeds=sorted(training),
        validation_seeds=sorted(validation),
        models=models,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("dataset", "pairs", "parent", "vote", "weighted", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = verify(args.dataset, args.pairs, args.parent, args.vote, args.weighted)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
