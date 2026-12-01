"""Bind deployed-controller fork returns to native attention input and action classes."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from distill_preview import CAPACITY, classes, digest, pack_root, write_data
from fit_pairs import INPUTS
from public_mcts_labels import candidate_class, canonical
from student_combo_targets import replay_step, shapes_and_kicks

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from retro_reentry import load_rollout


def append_live(path, columns, pairs, engine, rules, horizon):
    report = json.loads(path.read_bytes())
    if report["horizon"] != horizon or report["tails"] < 1:
        raise ValueError("Require complete fork games at the training horizon")
    roots = {
        (r["seed"], r["lock"]): r
        for r in report["selection"]
        if r.get("lock") and not r.get("excluded")
    }
    by_root = defaultdict(dict)
    excluded = []
    for row in report["forks"]:
        key = row["seed"], row["lock"]
        assert row["trial"] not in by_root[key]
        arms = row["arms"]
        names = (
            ("actual", "alternative")
            if "actual" in arms
            else ("selected", "paired_fit")
        )
        scores = []
        for arm in names:
            g = arms[arm]
            if (
                g["live"]["breaks"]
                or g["live"]["own_death"]
                or g["live"]["censored"]
                or g["live"]["misses"]
            ):
                break
            ep = g["endpoints"][str(horizon)]
            if ep["locks"] != horizon or ep["died"] or ep["censored"]:
                break
            scores.append(10 * ep["credit"] + 3 * ep["stock"])
        by_root[key][row["trial"]] = scores[1] - scores[0] if len(scores) == 2 else None
    registered = set(roots)
    chosen = report["chosen"]
    if "frozen_sha256" in report:
        same_cohort = sorted(map(tuple, chosen)) == sorted(registered)
    else:
        same_cohort = len(registered) == len({k[0] for k in registered}) and sorted(
            chosen
        ) == sorted(k[0] for k in registered)
    if set(by_root) != registered or not same_cohort:
        raise ValueError(
            "Fork collection does not match its complete registered cohort"
        )
    registered_seeds = {k[0] for k in registered}
    for key, trials in sorted(by_root.items()):
        if sorted(trials) != list(range(report["tails"])):
            raise ValueError("Incomplete tail set")
        if None in trials.values():
            excluded.append(key)
            continue
        root = roots[key]
        shown, _, held, bank, combo = root["public"]
        assert len(shown) == 6 and bank >= 4 and held
        ps = np.asarray([shown[0], held, *shown[1:]], dtype=np.int32)
        board = np.asarray(root["board"], dtype=np.uint16)
        batch = engine.enumerate([board], [ps], [bank], [combo])
        if len(batch.moves) > CAPACITY:
            raise ValueError("Root exceeds model capacity")
        ids, _ = classes(batch, bank)
        ks = {canonical(keys): i for i, keys in enumerate(batch.keys)}
        names = (
            ("actual", "alternative")
            if "actual" in root["actions"]
            else ("selected", "paired_fit")
        )
        cls = []
        for n in names:
            act = root["actions"][n]
            keys = canonical(act["keys"])
            st = replay_step(
                tuple(map(int, board)), shown, 0, held, bank, combo, keys, rules
            )
            assert (
                tuple(act["effect"]) == st.effects
                and tuple(act["board"]) == st.board
                and st.hold == act["hold"]
            )
            group, _ = candidate_class(
                batch, ids, ks, keys, st.effects, st.board, st.hold
            )
            if group < 0:
                raise ValueError((key, n, "Root outside physical admission"))
            cls.append(group)
        if cls[0] == cls[1]:
            raise ValueError("Alternatives denote the same outcome class")
        ix = len(columns["group"])
        data = pack_root(board, ps, bank, combo, batch.moves)
        data.update(class_ids=ids, group=key[0], lock=key[1])
        for k, v in data.items():
            columns[k].append(v)
        pairs.append(
            dict(
                seed=key[0],
                lock=key[1],
                row=ix,
                left=cls[1],
                right=cls[0],
                tenths=[trials[t] for t in sorted(trials)],
                origin=path.name,
            )
        )
    return registered_seeds, excluded, report["profile"]["checkpoint"]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("pair_output", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("holdout", type=Path)
    a = p.parse_args()
    if a.pair_output.exists():
        p.error("Use a fresh pair destination")
    d = Path(__file__).resolve().parent
    baseline = d / "hybrid_policy_labels16_01.npz"
    base_pairs = d / "fork_action_labels01.json"
    old = json.loads(base_pairs.read_bytes())
    assert digest(baseline) == old["dataset_sha256"]
    original = json.loads(baseline.with_suffix(".json").read_bytes())
    identity = original["sources"][0]["profile"]["checkpoint_sha256"]
    assert all(
        s["profile"]["checkpoint_sha256"] == identity for s in original["sources"]
    )
    pairs = []
    columns = defaultdict(list)
    old_indices = [r["row"] for r in old["pairs"]]
    with np.load(baseline, allow_pickle=False) as base:
        for k in (*INPUTS, "group", "lock", "class_ids"):
            columns[k].extend(base[k][old_indices])
    pairs.extend(
        dict(r, row=i, origin=base_pairs.name) for i, r in enumerate(old["pairs"])
    )
    train = set(old["train_seeds"])
    valid = set(old["validation_seeds"])
    engine = load_rollout()
    rules = shapes_and_kicks()
    sources = []
    excluded = {}
    for path in (a.fit, a.holdout):
        seeds, skip, ckpt = append_live(path, columns, pairs, engine, rules, 32)
        if ckpt != identity or seeds & (train | valid):
            raise ValueError("Overlapping groups or incompatible playback checkpoint")
        excluded[path.name] = skip
        if path == a.fit:
            # Hold out the two smallest hash ranks before fitting.
            order = sorted(
                seeds,
                key=lambda s: sha256(
                    f"qtris-live-fork-validation/{s}".encode()
                ).digest(),
            )
            valid.update(order[:2])
            train.update(order[2:])
        else:
            valid.update(seeds)
        sources.append(
            dict(
                file=path.name,
                sha256=digest(path),
                profile=dict(checkpoint_sha256=ckpt),
            )
        )
    write_data(
        a.output,
        {k: np.asarray(v) for k, v in columns.items()},
        dict(
            format="qtris-combined-fork-inputs-v1",
            sources=[*original["sources"], *sources],
            base_pairs_sha=digest(base_pairs),
            excluded=excluded,
        ),
    )
    a.pair_output.write_text(
        json.dumps(
            dict(
                dataset_sha256=digest(a.output),
                train_seeds=sorted(train),
                validation_seeds=sorted(valid),
                pairs=pairs,
            ),
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
