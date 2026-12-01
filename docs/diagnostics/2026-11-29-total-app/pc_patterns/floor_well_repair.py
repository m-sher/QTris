"""Find bank-preserving visible routes that clear the starting floor."""

from argparse import ArgumentParser
from gzip import decompress
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from chain_audit import landing, shapes_and_kicks
from floor_well_census import pocket
from recurrent35 import BITS, Layer, initial, order_distinct, unfold
from retro_reentry import load_rollout
from visible_survival_audit import core, real_replay


def bottom_mask_table(shapes):
    table = np.zeros((8, 4, 40, 10), dtype=np.uint16)
    for kind, rotations in shapes.items():
        for rot, cells in enumerate(rotations):
            left = min(x for _, x in cells)
            for y, x in cells:
                for c in range(10):
                    if 0 <= c + x - left < 10:
                        table[kind, rot, 39 - y, c] |= 1 << (c + x - left)
    return table


def route(engine, table, event, first, width):
    root = dict(
        board=first["board"],
        hold=event["pieces_before"][1],
        bank=first["effect"][0],
        combo=first["effect"][1],
    )
    raw = (event["pieces_before"][0], *event["pieces_before"][2:])
    assert root["hold"] and root["bank"] >= 4
    lay = [initial(root)]
    began = perf_counter()
    visits = 0
    for d, active in enumerate(raw):
        old = lay[-1]
        n = len(old.banks)
        supply = np.tile((active, 0, *raw[d + 1 :], *((1,) * d)), (n, 1))
        supply[:, 1] = old.holds
        batch = engine.enumerate(old.boards, supply, old.banks, old.combos)
        parent = np.repeat(np.arange(n), np.diff(batch.offsets))
        visits += len(parent)
        move = batch.moves.astype(int)
        bank, combo, lines, attack, deaths = batch.effects.T
        kind = np.where(move[:, 0], old.holds[parent], active)
        touched = table[kind, move[:, 1], move[:, 3], move[:, 2]]
        full = (old.boards[parent, -1] | touched) == 1023
        alive = (bank >= old.banks[parent]) & (deaths == 0)
        found = alive & full
        gen = old.generated[parent] + attack
        held = batch.next_pieces[:, 1]

        def layer(ids):
            return Layer(
                batch.boards[ids],
                held[ids],
                bank[ids],
                combo[ids],
                gen[ids],
                np.zeros(len(ids)),
                parent[ids],
                batch.keys[ids],
                batch.effects[ids],
            )

        if np.any(found):
            ids = np.flatnonzero(found)
            best = ids[
                np.lexsort((ids, batch.board_cost[ids], -gen[ids] - bank[ids]))[0]
            ]
            return (
                unfold([*lay, layer([best])], 0),
                visits,
                1000 * (perf_counter() - began),
            )
        if not np.any(alive):
            break
        ids = np.flatnonzero(alive)
        # Rank floor access by the cells covering its unfilled columns and native cost.
        board = batch.boards[ids]
        gaps = (1023 ^ board[:, -1])[:, None]
        cover = BITS[board[:, -8:-1] & gaps].sum(axis=1).astype(int)
        cost = (
            batch.board_cost[ids]
            + 2 * cover
            - 4 * BITS[board[:, -1]].astype(int)
            - 2 * gen[ids]
        )
        ordered = ids[np.argsort(cost, kind="stable")]
        ids = order_distinct(ordered, batch.boards, held, bank, combo)[:width]
        lay.append(layer(ids))
    return [], visits, 1000 * (perf_counter() - began)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--from-lock", type=int, default=115)
    p.add_argument("--to-lock", type=int, default=206)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output")
    g = next(
        g
        for g in json.loads(decompress(args.src.read_bytes()))["physical"]
        if g["own_death"]
    )
    tr = g["trajectory"]
    engine = load_rollout()
    rules = shapes_and_kicks()
    table = bottom_mask_table(rules[0])
    env = core()
    result = dict(seed=g["seed"], width=args.width, rows=[])
    for lock in range(args.from_lock, args.to_lock + 1):
        i = lock - 1
        b = tr[i - 1]["board"]
        path, n, ms = route(engine, table, tr[i], tr[i - 1], args.width)
        if path:
            proof = real_replay(g, i, [s["keys"] for s in path], rules, env)
            assert all(
                (p["board"], p["effect"], p["hold"])
                == (s["board"], s["effect"], s["hold"])
                for p, s in zip(proof, path, strict=True)
            )
            q = tr[i]["pieces_before"]
            raw = (q[0], *q[2:])
            hand = q[1]
            prev = b
            for d, step in enumerate(path):
                key = step["keys"]
                swap = key[0] == 1
                _, cells = landing(
                    prev, hand if swap else raw[d], key[int(swap) :], rules
                )
                fills = prev[-1]
                for y, x in cells:
                    if y == 39:
                        fills |= 1 << x
                assert (fills == 1023) == (d == len(path) - 1)
                hand = step["hold"]
                prev = step["board"]
        result["rows"].append(
            dict(lock=lock, depth=pocket(b)[0], ms=ms, visits=n, route=path)
        )
    with args.out.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
