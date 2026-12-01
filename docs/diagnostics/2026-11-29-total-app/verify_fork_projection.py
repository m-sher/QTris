"""Verify paired return labels and the saved projection without TensorFlow."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from verify_attention_fallback_fit import digest, fingerprints, variables

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import landing, shapes_and_kicks
from retro_reentry import load_rollout
from visible_survival_audit import place


def classes(engine, board, pieces, bank, combo, class_ids, decisions, rules):
    choices = engine.enumerate([board], [pieces], [bank], [combo])
    active, hold, preview = pieces[:3]
    outputs = {}
    used = min(len(choices.keys), len(class_ids))
    for keys in decisions:
        swap = keys[0] == 1
        kind = (hold or preview) if swap else active
        pose, cells = landing(board, kind, keys[swap:], rules)
        settled, effect = place(board, cells, pose[-1], bank, combo)
        valid = (
            np.all(choices.boards[:used] == settled, axis=1)
            & np.all(choices.effects[:used, :4] == effect, axis=1)
            & (choices.effects[:used, 4] == 0)
            & (choices.moves[:used, 0] == swap)
            & (choices.next_pieces[:used, 1] == (active if swap else hold))
            & (class_ids[:used] >= 0)
        )
        (outputs[keys],) = set(map(int, class_ids[:used][valid]))
    return outputs


def raw_pairs(dataset, labels, forks, allowed_sources):
    ids = list(zip(map(int, dataset["group"]), map(int, dataset["lock"]), strict=True))
    timeline = {root: i for i, root in enumerate(ids)}
    assert len(timeline) == len(ids)
    board, pieces = dataset["full_board"], dataset["pieces"]
    state, action_ids = dataset["state"], dataset["class_ids"]
    rules, engine = shapes_and_kicks(), load_rollout()
    actual = {}
    roots = set()
    worlds = 0
    for fork in forks:
        data = json.loads(fork.read_bytes())
        assert labels["fork_sha256"][fork.name] == digest(fork)
        assert data["source_sha256"] in allowed_sources
        schedule = defaultdict(list)
        for event in data["rows"]:
            if event["requested_horizon"] == 32:
                schedule[event["seed"], event["lock"]].append(event)
        for root, ply in schedule.items():
            roots.add(root)
            i = timeline[root]
            b, c = map(int, state[i, :2])
            stock = sum(int(row).bit_count() for row in board[i])
            keys = {tuple(r["keys"]) for r in ply}
            matched = classes(
                engine, board[i], pieces[i], b, c, action_ids[i], keys, rules
            )
            returns = defaultdict(dict)
            for r in ply:
                assert r["locks"] == 32 and not r["died"] and not r["breaks"]
                assert r["initial_bank"] == b and r["initial_stock"] == stock
                assert (r["occupied"] - stock - 32 * 4) % 10 == 0
                favorable = (r["attack"] + r["bank"] - b) * 10
                favorable += (r["occupied"] - stock) * 3
                by_trial = returns[matched[tuple(r["keys"])]]
                assert by_trial.get(r["trial"], favorable) == favorable
                by_trial[r["trial"]] = favorable
            worlds += data["tails"]
            for left, right in combinations(sorted(returns), 2):
                left_scores, right_scores = returns[left], returns[right]
                assert (
                    left_scores.keys()
                    == right_scores.keys()
                    == set(range(data["tails"]))
                )
                deltas = [
                    left_scores[j] - right_scores[j] for j in range(data["tails"])
                ]
                key = *root, left, right
                if len(deltas) > len(actual.get(key, (i, []))[1]):
                    actual[key] = i, deltas
    expected = {}
    for row in labels["pairs"]:
        key = tuple(row[k] for k in ("seed", "lock", "left", "right"))
        assert key not in expected
        expected[key] = row["row"], row["tenths"]
    assert actual == expected
    return len(roots), worlds, len(actual)


def metric_audit(labels, fit):
    rows = labels["pairs"]
    targets = []
    means = []
    for row in rows:
        d = np.asarray(row["tenths"]) / 10
        targets.append((1 + (d > 0).sum() + 0.5 * (d == 0).sum()) / (len(d) + 2))
        means.append(d.mean())
    targets, means = np.asarray(targets, dtype=np.float32), np.asarray(means)
    seeds = sorted(
        {r["seed"] for r in rows},
        key=lambda seed: sha256(f"qtris-fork-fit/{seed}".encode()).digest(),
    )
    assert seeds[:2] == fit["validation_seeds"] == labels["validation_seeds"]
    assert seeds[2:] == fit["train_seeds"] == labels["train_seeds"]
    train = np.array([r["seed"] in fit["train_seeds"] for r in rows])
    metric = {}
    for stage in ("before", "after"):
        margins = np.array(fit[stage]["margins"], dtype=np.float32)
        assert margins.shape == targets.shape and np.isfinite(margins).all()
        metric[stage] = {}
        for split, mask in (("train", train), ("validation", ~train)):
            m, y = margins[mask], targets[mask]
            values = dict(
                rows=len(m),
                cross_entropy=float(np.mean(np.logaddexp(0, m) - y * m)),
                credit_above_right=float(np.mean((m > 0) * means[mask])),
                favors_left=int(sum(m > 0)),
            )
            for name, value in values.items():
                np.testing.assert_allclose(value, fit[stage][split][name], rtol=1e-6)
            metric[stage][split] = values
    rng = np.random.default_rng(fit["seed"])
    chosen = np.flatnonzero(train)
    samples = [
        idx
        for _ in range(fit["optimizer_steps"])
        for idx in rng.choice(chosen, fit["batch"], replace=False)
    ]
    return dict(
        recomputed=metric,
        sampled_train_rows=len(set(samples)),
        sampled_per_train_seed=Counter(rows[i]["seed"] for i in samples),
    )


def weights_audit(parent, candidate, fit):
    original, saved = fingerprints(parent), fingerprints(candidate)
    assert original == fit["source_sha256"]
    assert (
        original[parent.name + ".objective.json"]
        == saved[candidate.name + ".objective.json"]
    )
    before, after = variables(parent), variables(candidate)
    assert before.keys() == after.keys()
    changes = {}
    for name, (shape, payload) in before.items():
        later_shape, later = after[name]
        assert shape == later_shape and len(later) == len(payload)
        if later != payload:
            a, b = (np.frombuffer(data, dtype="<f4") for data in (payload, later))
            assert np.isfinite(a).all() and np.isfinite(b).all()
            changes[name] = dict(
                elements=len(a), max_abs_delta=float(np.abs(a - b).max())
            )
    assert set(changes) == {"model/score_top/kernel"}
    assert (
        changes["model/score_top/kernel"]["max_abs_delta"] == fit["max_kernel_change"]
    )
    return dict(
        parent=original, candidate=saved, model_tensors=len(before), changed=changes
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "candidate", "labels", "dataset", "fit", "log", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("forks", nargs="+", type=Path)
    args = p.parse_args()
    evidence, fit = (json.loads(path.read_bytes()) for path in (args.labels, args.fit))
    assert digest(args.labels) == fit["labels_sha256"]
    assert digest(args.dataset) == evidence["dataset_sha256"]
    manifest = json.loads(args.dataset.with_suffix(".json").read_bytes())
    allowed_sources = {s["sha256"] for s in manifest["sources"]}
    assert all(
        source["profile"]["checkpoint_sha256"] == fit["source_sha256"]
        for source in manifest["sources"]
    )
    log = args.log.read_text()
    assert fit["gpu"].endswith("/device:GPU:0") and "device:GPU:0" in log
    assert "StreamExecutor device" in log and "platform CUDA" in log
    with np.load(args.dataset, allow_pickle=False) as dataset:
        root_count, tails, count = raw_pairs(
            dataset, evidence, args.forks, allowed_sources
        )
    result = dict(
        **weights_audit(args.parent, args.candidate, fit),
        **metric_audit(evidence, fit),
        root_count=root_count,
        sampled_root_tail_cases=tails,
        pair_count=count,
        labels_sha256=digest(args.labels),
        dataset_sha256=digest(args.dataset),
        fit_sha256=digest(args.fit),
        gpu_fit_log_sha256=digest(args.log),
        recorded_device=fit["gpu"],
        forks=evidence["fork_sha256"],
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
