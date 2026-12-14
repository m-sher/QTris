"""Predict independent public search votes from one tree and the attention prior."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from pc_patterns.chain_audit import (
    FULL,
    PIECES,
    landing,
    score,
    seed_draws,
    shapes_and_kicks,
)
from search_geometry_prior import fit, loss_and_probabilities


def public_features(before, move, keys, bank, combo, rules):
    swap = keys[0] == 1
    played = (move[1] or move[2]) if swap else move[0]
    held = move[0] if swap else move[1]
    board = before.copy()
    pose, cells = landing(board, played, keys[int(swap) :], rules)
    for row, col in cells:
        board[row] |= 1 << col
    lines = board.count(FULL)
    board = [0] * lines + [v for v in board if v != FULL]
    (after, _, attack), _, _ = score(lines, pose[-1], not any(board), bank, combo)
    heights = [
        max((40 - y for y, bits in enumerate(board) if bits & (1 << c)), default=0)
        for c in range(10)
    ]
    holes = sum(heights) - sum(v.bit_count() for v in board)
    return (
        [
            attack,
            lines,
            after - bank,
            int(swap),
            int(held == 6),
            max(heights),
            holes,
            sum(abs(a - b) for a, b in zip(heights, heights[1:])),
        ],
        held,
        played,
    )


def bag_bias(world):
    remaining = world["sampled_remainder"]
    future = remaining + [PIECES.index(p) for p in seed_draws(world["bag_rng"], 5)]
    bias = np.zeros(8)
    for i, piece in enumerate(future[:5]):
        weight = 1 / (1 + i)
        bias[piece] += weight
        pool = remaining if i < len(remaining) else range(1, 8)
        for p in pool:
            bias[p] -= weight / len(pool)
    return bias


def tensors(teacher, priors, source):
    records = teacher["rows"]
    n = len(records) * 8
    cap = max(r["exact_admitted"] for r in records)
    x = np.zeros((n, cap, 17))
    target = np.zeros((n, cap))
    offset = np.full((n, cap), -np.inf)
    seeds = np.empty(n, int)
    prior_index = {(r["seed"], r["lock"]): r for r in priors["rows"]}
    episodes = {g["seed"]: g["trajectory"] for g in source["episodes"]}
    rules = shapes_and_kicks()
    root_keys = []
    for ri, r in enumerate(records):
        row = prior_index[r["seed"], r["lock"]]
        logits = {tuple(keys): logit for keys, logit in row["candidates"]}
        worlds = r["worlds"]
        counts = [{tuple(v["keys"]): v["count"] for v in w["visits"]} for w in worlds]
        keys = sorted(counts[0], key=lambda k: (-logits[k], len(k), k))
        assert all(c.keys() == counts[0].keys() for c in counts)
        root_keys.append(keys)
        k = len(keys)
        game = episodes[r["seed"]]
        old = (
            game[r["lock"] - 2]
            if r["lock"] > 1
            else dict(board=[0] * 40, effect=[-1, -1])
        )
        move = game[r["lock"] - 1]["pieces_before"]
        f, held, played = zip(
            *(
                public_features(old["board"], move, ks, *old["effect"][:2], rules)
                for ks in keys
            ),
            strict=True,
        )
        held, played = np.asarray(held), np.asarray(played)
        base = np.asarray([logits[q] for q in keys])
        base -= base.max()
        mass = np.asarray([[c[q] for q in keys] for c in counts], float)
        for i, w in enumerate(worlds):
            j = 8 * ri + i
            rest = mass.sum(0) - mass[i]
            target[j, :k] = rest / rest.sum()
            log_count = np.log(mass[i] + 0.25)
            offset[j, :k] = log_count
            bias = bag_bias(w)
            frac = mass[i] / mass[i].sum()
            x[j, :k] = np.column_stack(
                (
                    log_count,
                    base,
                    np.sqrt(frac),
                    frac,
                    np.asarray(f),
                    bias[held],
                    bias[played],
                    bias[6] * (held == 6),
                    bias[1] * (held == 1),
                    bias[6] * frac,
                )
            )
            x[j, :k] -= x[j, :k].mean(axis=0)
            seeds[j] = r["seed"]
    return x, offset, target, seeds, root_keys


def stats(scores, q):
    selection = scores.argmax(axis=1)
    idx = np.arange(len(q))
    return dict(
        top1=float(np.mean(q[idx, selection] == q.max(axis=1))),
        heldout_visit_share=float(q[idx, selection].mean()),
        cross_entropy=float(loss_and_probabilities(scores, q)[0].mean()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "priors", "source", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    teacher, priors, source = (
        json.loads(q.read_bytes()) for q in (args.teacher, args.priors, args.source)
    )
    assert (
        teacher["source_sha256"]
        == priors["source_sha256"]
        == sha256(args.source.read_bytes()).hexdigest()
    )
    assert priors["teacher_sha256"] == sha256(args.teacher.read_bytes()).hexdigest()
    x, offset, q, seeds, keys = tensors(teacher, priors, source)
    mask = np.isfinite(offset)
    out = dict(
        parent=stats(offset, q),
        roots=len(keys),
        source_sha256=teacher["source_sha256"],
        models={},
    )
    for name, dim in (("prior_and_visits", 4), ("geometry_and_sampled_bag", 17)):
        predictions = np.empty_like(offset)
        folds = []

        def fitted(train):
            raw = x[:, :, :dim]
            scale = raw[train][mask[train]].std(axis=0).clip(0.05, None)
            w, convergence = fit(raw[train] / scale, offset[train], q[train])
            return w / scale, convergence

        for group in np.array_split(np.unique(seeds), 4):
            valid = np.isin(seeds, group)
            w, _ = fitted(~valid)
            predictions[valid] = offset[valid] + x[valid, :, :dim] @ w
            folds.append(
                dict(
                    seeds=group.tolist(),
                    parent=stats(offset[valid], q[valid]),
                    fitted=stats(predictions[valid], q[valid]),
                )
            )
        top = predictions.argmax(1)
        base = offset.argmax(1)
        changed = top != base
        w, convergence = fitted(np.ones(len(q), bool))
        out["models"][name] = dict(
            metrics=stats(predictions, q),
            folds=folds,
            changed=int(changed.sum()),
            weights=w.tolist(),
            optimizer=convergence,
            rows=[
                dict(
                    seed=r["seed"],
                    lock=r["lock"],
                    selected_keys=keys[i][top[i * 8]],
                    prior_keys=r["prior_keys"],
                )
                for i, r in enumerate(teacher["rows"])
            ],
        )
    with args.output.open("x") as f:
        json.dump(out, f, separators=(",", ":"))
    print(out["parent"], {k: v["metrics"] for k, v in out["models"].items()})


if __name__ == "__main__":
    main()
