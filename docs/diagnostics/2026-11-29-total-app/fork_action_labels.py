"""Build paired policy targets from matched first actions on lawful common tails."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from distill_preview import classes
from public_mcts_labels import candidate_class, canonical
from student_combo_targets import replay_step, shapes_and_kicks

sys.path.insert(0, str(Path(__file__).parent / "pc_patterns"))
from retro_reentry import load_rollout


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("forks", type=Path, nargs="+")
    a = p.parse_args()
    data = dict(np.load(a.labels, allow_pickle=False))
    manifest = json.loads(a.labels.with_suffix(".json").read_bytes())
    engine, rules = load_rollout(), shapes_and_kicks()
    indices = {
        (int(s), int(lock)): i
        for i, (s, lock) in enumerate(zip(data["group"], data["lock"], strict=True))
    }
    allowed = {r["sha256"] for r in manifest["sources"]}
    root_maps = {}
    pairs = {}
    for path in a.forks:
        report = json.loads(path.read_bytes())
        assert report["source_sha256"] in allowed
        worlds = defaultdict(lambda: defaultdict(dict))
        for row in report["rows"]:
            if row["requested_horizon"] != 32:
                continue
            key = row["seed"], row["lock"]
            i = indices[key]
            assert not row["died"] and not row["breaks"] and row["locks"] == 32
            if key not in root_maps:
                board, pieces = data["full_board"][i], data["pieces"][i]
                b, c = map(int, data["state"][i, :2])
                batch = engine.enumerate([board], [pieces], [b], [c])
                ids, _ = classes(batch, b)
                assert np.array_equal(ids, data["class_ids"][i])
                root_maps[key] = (
                    batch,
                    ids,
                    {canonical(k): j for j, k in enumerate(batch.keys)},
                    {},
                )
            batch, ids, key_slots, mapped = root_maps[key]
            keys = tuple(row["keys"])
            if keys not in mapped:
                board, pieces = data["full_board"][i], data["pieces"][i]
                b, c = map(int, data["state"][i, :2])
                raw = (int(pieces[0]), *map(int, pieces[2:]))
                stepped = replay_step(
                    tuple(map(int, board)), raw, 0, int(pieces[1]), b, c, keys, rules
                )
                group, _ = candidate_class(
                    batch,
                    ids,
                    key_slots,
                    keys,
                    stepped.effects,
                    stepped.board,
                    stepped.hold,
                )
                assert group >= 0
                mapped[keys] = group
            group = mapped[keys]
            # Integer tenths include the explicitly recorded endpoint stock correction.
            score = 10 * (row["attack"] + row["bank"] - row["initial_bank"]) + 3 * (
                row["occupied"] - row["initial_stock"]
            )
            record = worlds[key][group]
            assert row["trial"] not in record or record[row["trial"]] == score
            record[row["trial"]] = score
        for (seed, lock), arms in worlds.items():
            for left, right in combinations(sorted(arms), 2):
                assert arms[left].keys() == arms[right].keys()
                delta = [arms[left][t] - arms[right][t] for t in sorted(arms[left])]
                key = (seed, lock, left, right)
                if key not in pairs or len(pairs[key]["tenths"]) < len(delta):
                    pairs[key] = dict(
                        seed=seed,
                        lock=lock,
                        row=indices[seed, lock],
                        left=left,
                        right=right,
                        tenths=delta,
                    )
    seeds = sorted(
        {k[0] for k in pairs},
        key=lambda v: sha256(f"qtris-fork-fit/{v}".encode()).digest(),
    )
    assert len(seeds) >= 4
    valid = seeds[:2]
    out = dict(
        dataset_sha256=digest(a.labels),
        fork_sha256={f.name: digest(f) for f in a.forks},
        validation_seeds=valid,
        train_seeds=seeds[2:],
        pairs=list(pairs.values()),
    )
    with a.out.open("x") as target:
        json.dump(out, target, indent=2)
        target.write("\n")
    print(
        len(root_maps),
        len(pairs),
        sum(r["seed"] in valid for r in pairs.values()),
        valid,
    )


if __name__ == "__main__":
    main()
