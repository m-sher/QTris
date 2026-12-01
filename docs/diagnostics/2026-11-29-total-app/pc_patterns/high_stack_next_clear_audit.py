"""Check whether the public next lock protects a screened scoring setup."""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from chain_audit import landing
from revealed_survival_audit import candidates, load_rollout
from visible_survival_audit import height, holes, place, root, shapes_and_kicks


@cache
def geometry(board):
    return height(board), holes(board)


def action_effect(board, pieces, bank, combo, keys, rules):
    active, hold, preview = pieces[:3]
    swap = keys[0] == 1
    piece = (hold or preview) if swap else active
    pose, cells = landing(board, piece, keys[swap:], rules)
    settled, effects = place(board, cells, pose[-1], bank, combo)
    return settled, active if swap else hold, effects


def next_attacks(engine, rows, shown, hold):
    boards, pieces, banks, combos = [], [], [], []
    for board, after_hold, (bank, combo, _, _), keys in rows:
        advance = 2 if keys[0] == 1 and not hold else 1
        visible = shown[advance:]
        queue = (visible[0], after_hold, *visible[1:])
        queue += (1,) * (7 - len(queue))
        boards.append(board)
        pieces.append(queue)
        banks.append(bank)
        combos.append(combo)
    batch = engine.enumerate(boards, pieces, banks, combos)
    attacks = []
    for i, (start, end) in enumerate(zip(batch.offsets[:-1], batch.offsets[1:])):
        effects = batch.effects[start:end]
        keep = (effects[:, 0] >= banks[i]) & (effects[:, 2] > 0) & (effects[:, 4] == 0)
        attacks.append(int(np.max(effects[keep, 3], initial=0)))
    return attacks


def audit(engine, game, row, rules):
    i = row["lock"] - 1
    board, shown, hold, bank, combo = root(game, i)
    event = game["trajectory"][i]
    public = event["pieces_before"]
    _, initial_holes = geometry(board)
    pool = candidates(engine, board, public, bank, combo)
    pool = [
        (tuple(a["board"]), a["hold"], tuple(a["effect"][:4]), a["keys"])
        for a in pool
        if a["effect"][0] >= bank
    ]
    alternatives = [a for a in pool if geometry(a[0])[1] <= initial_holes]
    unsafe = [
        (*action_effect(board, public, bank, combo, keys, rules), keys)
        for keys in map(tuple, row["excluded"])
    ]
    batches = unsafe + alternatives
    attacks = dict(
        zip(batches, next_attacks(engine, batches, shown, hold), strict=True)
    )
    scores = []
    for action in unsafe:
        after_peak, after_holes = geometry(action[0])
        b, _, _, attack = action[2]
        assert after_holes >= initial_holes + 8
        rivals = [
            alternate
            for alternate in alternatives
            if geometry(alternate[0])[0] <= after_peak
            and alternate[2][0] >= b
            and alternate[2][3] >= attack
        ]
        assert rivals
        best = max(attacks[a] for a in rivals)
        scores.append(
            dict(
                keys=action[3],
                next_attack=attacks[action],
                best_replacement_next=best,
                restored=attacks[action] > best,
            )
        )
    return dict(
        lock=i + 1,
        chosen_keys=row["chosen_keys"],
        chosen_excluded=row["chosen_excluded"],
        scores=scores,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("census", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("source_dir", type=Path)
    args = p.parse_args()
    raw = args.census.read_bytes()
    source = json.loads(raw)
    engine, rules = load_rollout(), shapes_and_kicks()
    records = []
    for panel in source["panels"]:
        contents = (args.source_dir / panel["source"]).read_bytes()
        assert panel["source_sha256"] == sha256(contents).hexdigest()
        games = {g["seed"]: g for g in json.loads(contents)[panel["name"]]}
        for entry in panel["roots"]:
            game = games[entry["seed"]]
            roots = [
                audit(engine, game, row, rules)
                for row in entry["roots"]
                if row["excluded"]
            ]
            records.append(
                dict(
                    source=panel["source"],
                    arm=panel["name"],
                    seed=entry["seed"],
                    roots=roots,
                )
            )
    with args.out.open("x") as out:
        json.dump(
            dict(census_sha256=sha256(raw).hexdigest(), games=records),
            out,
            separators=(",", ":"),
        )
        out.write("\n")


if __name__ == "__main__":
    main()
