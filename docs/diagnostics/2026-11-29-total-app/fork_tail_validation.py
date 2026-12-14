"""Test first-move selection on a public bag tail held out from ranking."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def credits(row):
    bank = row["bank"] if row["bank"] >= 4 else 0
    total = row["attack"] + bank
    return total, total + 0.3 * row["occupied"]


def evaluate(roots, alternative, rank_horizon):
    seeds = defaultdict(list)
    for (seed, _), data in roots.items():
        if data[0, 32, 1]["keys"] == data[0, 32, alternative]["keys"]:
            continue
        for test in range(4):
            advantage = sum(
                credits(data[train, rank_horizon, alternative])[1]
                - credits(data[train, rank_horizon, 1])[1]
                for train in range(4)
                if train != test
            )
            switch = advantage > 1e-8
            chosen = alternative if switch else 1
            base = credits(data[test, 32, 1])
            target = credits(data[test, 32, chosen])
            seeds[seed].append([switch, target[0] - base[0], target[1] - base[1]])
    sums = np.array([np.sum(rows, axis=0) for rows in seeds.values()])
    counts = np.array([len(rows) for rows in seeds.values()])
    draws = np.random.default_rng(8965041).integers(
        len(counts), size=(20000, len(counts))
    )
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return dict(
        trials=int(counts.sum()),
        switches=int(sums[:, 0].sum()),
        delta_total=float(sums[:, 1].sum() / counts.sum()),
        delta_adjusted=float(sums[:, 2].sum() / counts.sum()),
        adjusted_seed_interval=np.quantile(means[:, 2], [0.025, 0.975]).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = json.loads(args.source.read_bytes())
    assert source["tails"] == 4 and source["horizon"] == 32
    roots = defaultdict(dict)
    for row in source["rows"]:
        assert (
            not row["died"]
            and not row["breaks"]
            and row["locks"] == row["requested_horizon"]
        )
        for arm in row["arms"]:
            roots[row["seed"], row["lock"]][
                row["trial"], row["requested_horizon"], arm
            ] = row
    print(
        json.dumps(
            {
                name: {h: evaluate(roots, arm, h) for h in (8, 16, 32)}
                for name, arm in (("attention_prior", 0), ("search_640", 2))
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
