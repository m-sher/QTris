"""Check bottom contact against scalar keys and recover observed floor clears."""

from argparse import ArgumentParser
from gzip import decompress
from pathlib import Path
import json

import numpy as np

from chain_audit import landing, shapes_and_kicks
from floor_well_repair import bottom_mask_table, route
from retro_reentry import load_rollout
from visible_survival_audit import core, real_replay


def controls(census, folder):
    for file, panel in census.items():
        if file.startswith("well_discovery"):
            continue
        raw = (folder / file).read_bytes()
        data = json.loads(decompress(raw) if file.endswith(".gz") else raw)
        for arm, rows in panel["arms"].items():
            games = {g["seed"]: g for g in data[arm]}
            for row in rows:
                for root in row["pockets"]:
                    if root["threshold"] == 2 and root["floor_clear_in"] is not None:
                        yield (
                            games[row["seed"]],
                            root["start"] - 1,
                            root["floor_clear_in"],
                        )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("census", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    stats = json.loads(decompress(args.census.read_bytes()))
    rules = shapes_and_kicks()
    env = core()
    eng = load_rollout()
    table = bottom_mask_table(rules[0])
    found = []
    for game, index, span in controls(stats, args.census.parent.parent):
        i = max(index, index + span - 6)
        trace = game["trajectory"]
        prior = trace[i - 1]
        evt = trace[i]
        q = evt["pieces_before"]
        board = prior["board"]
        batch = eng.enumerate([board], [q], [prior["effect"][0]], [prior["effect"][1]])
        for move, keys in zip(batch.moves, batch.keys, strict=True):
            swap, rot, col, y, _ = map(int, move)
            k = q[1] if swap else q[0]
            inp = keys[: np.flatnonzero(keys == 10)[0] + 1].tolist()
            pose, cells = landing(board, k, inp[swap:], rules)
            assert pose == tuple(map(int, move[1:]))
            bits = sum(1 << x for r, x in cells if r == 39)
            assert int(table[k, rot, y, col]) == bits
        plan, _, _ = route(eng, table, evt, prior, 24)
        if plan:
            proof = real_replay(game, i, [s["keys"] for s in plan], rules, env)
            raw = (q[0], *q[2:])
            hold = q[1]
            before = board
            for d, (m, s) in enumerate(zip(plan, proof, strict=True)):
                assert (s["board"], s["effect"], s["hold"]) == (
                    m["board"],
                    m["effect"],
                    m["hold"],
                )
                keys = m["keys"]
                swap = keys[0] == 1
                _, cells = landing(
                    before, hold if swap else raw[d], keys[int(swap) :], rules
                )
                fills = before[-1] | sum(1 << x for rr, x in cells if rr == 39)
                assert (fills == 1023) == (d == len(plan) - 1)
                before = m["board"]
                hold = m["hold"]
        found.append(
            dict(
                seed=game["seed"],
                index=i,
                classes=len(batch.moves),
                factual_distance=index + span - i,
                found=len(plan),
                keys=[s["keys"] for s in plan],
            )
        )
    with args.output.open("x") as f:
        json.dump(found, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
