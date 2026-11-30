"""Test archived setup decisions with fresh bag suffixes and a frozen continuation."""

import argparse
import json
from pathlib import Path

import numpy as np
from branches import Rollouts, World


def legal_tail(mask, seed, length):
    rng = np.random.default_rng(seed)
    pieces = np.arange(1, 8, dtype=np.int64)
    remain = pieces[(mask & (1 << (pieces - 1))) != 0]
    out = list(rng.permutation(remain))
    while len(out) < length:
        out.extend(rng.permutation(pieces))
    return np.asarray(out, np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", default="checkpoints/1v1_placement_az/ckpt-1325")
    p.add_argument("--tails", type=int, default=4)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--batch-roots", type=int, default=12)
    args = p.parse_args()
    with np.load(
        Path(__file__).with_name("archive_prefixes.npz"), allow_pickle=False
    ) as d:
        examples = dict(d)
    player = Rollouts(args.checkpoint)
    rows = []
    for first in range(0, len(examples["archive_row"]), args.batch_roots):
        worlds, forced, meta = [], [], []
        for i in range(
            first, min(first + args.batch_roots, len(examples["archive_row"]))
        ):
            row = int(examples["archive_row"][i])
            bank = int(examples["b2b"][i])
            cells = sum(int(x).bit_count() for x in examples["boards"][i])
            pieces = np.r_[
                examples["active"][i], examples["hold"][i], examples["preview"][i]
            ].astype(np.int64)
            for j in range(args.tails):
                tail = legal_tail(
                    int(examples["remainder_mask"][i]), [416271, row, j], args.steps + 6
                )
                for arm, act in [
                    ("policy", None),
                    ("archive", examples["suggested"][i]),
                    ("clear", examples["alternative_clear"][i]),
                ]:
                    if act is not None and act[0] < 0:
                        continue
                    worlds.append(
                        World(
                            examples["boards"][i],
                            pieces,
                            bank,
                            int(examples["combo"][i]),
                            tail,
                        )
                    )
                    forced.append(act)
                    meta.append(
                        dict(
                            root=row,
                            kind=int(examples["kind"][i]),
                            group=int(examples["group"][i]),
                            prefix=int(examples["prefix_index"][i]),
                            tail=j,
                            arm=arm,
                            initial_bank=bank,
                            initial_cells=cells,
                        )
                    )
        for step in range(args.steps):
            inds = [j for j, w in enumerate(worlds) if not w.died]
            if inds:
                live = [worlds[j] for j in inds]
                batch, actions = player.decide(
                    live, [forced[j] for j in inds] if step == 0 else None
                )
                for j, w, a in zip(inds, live, actions):
                    if step == 0:
                        meta[j]["played"] = list(map(int, batch.moves[a]))
                    w.play(batch, a)
            if step + 1 in {12, 24, args.steps}:
                for m, w in zip(meta, worlds):
                    a = w.summary()
                    a["credit"] = (
                        a["attack"]
                        + (a["bank"] if not a["died"] and a["bank"] >= 4 else 0)
                        - (m["initial_bank"] if m["initial_bank"] >= 4 else 0)
                    )
                    rows.append(dict(**m, **a, horizon=step + 1))
        args.output.write_text(json.dumps(rows))
        print("completed roots", first + args.batch_roots, flush=True)


if __name__ == "__main__":
    main()
