"""Keep several physically distinct successors that can still earn 42 credits."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from chain_audit import shapes_and_kicks
from combo_refill_play import fixture
from known_book_keycheck import core
from pc10_early_pc5 import draw_positions, output, read, replay
from recurrent35 import BITS, Layer, initial, order_distinct, stock, unfold
from retro_reentry import load_rollout
from retro_retile_closure import digest
from verify_stock_neutral_finish import upper


def search(engine, root, raw, horizon, need, target_rows, width):
    layers = [initial(root)]
    work = Counter()
    stock0 = stock(root["board"])
    for d in range(horizon):
        old = layers[-1]
        n = len(old.banks)
        queue = np.column_stack(
            (np.full(n, raw[d]), old.holds, np.tile(raw[d + 1 : d + 6], (n, 1)))
        )
        batch = engine.enumerate(old.boards, queue, old.banks, old.combos)
        par = np.repeat(np.arange(n), np.diff(batch.offsets))
        bank, combo, lines, attack, dead = batch.effects.T
        cells = BITS[batch.boards].sum(axis=1).astype(int)
        rows = (stock0 + 4 * (d + 1) - cells) // 10
        left = target_rows - rows
        hand = batch.next_pieces[:, 1]
        gen = old.generated[par] + attack
        credit = gen + bank - root["bank"]
        allowed = (dead == 0) & (bank >= old.banks[par]) & (cells > 0) & (left >= 0)
        slots = np.flatnonzero(allowed)
        if not len(slots):
            break
        triples, membership = np.unique(
            np.column_stack((hand[slots], left[slots], combo[slots])),
            axis=0,
            return_inverse=True,
        )
        bounds = np.array(
            [
                upper(tuple(raw[d + 1 : horizon]), int(a), 0, int(b), int(c))
                for a, b, c in triples
            ]
        )
        viable = (bounds[membership] >= 0) & (
            bounds[membership] + credit[slots] >= need
        )
        slots = slots[viable]
        if not len(slots):
            break
        work["viable"] += len(slots)
        # Give priority to actual early attack while retaining positions ready to clear.
        missing = 10 - BITS[batch.boards[slots, -12:]].astype(int)
        near = np.sort(missing, axis=1)[:, :3]
        rank = (
            credit[slots]
            - 2.65 * rows[slots]
            + 0.9 * np.maximum(0, combo[slots])
            - 0.48 * near.sum(axis=1)
            - 0.05 * batch.board_cost[slots]
        )
        ordered = slots[np.argsort(-rank, kind="stable")]
        ordered = order_distinct(ordered, batch.boards, hand, bank, combo)
        ceiling = (width + 1) // 2
        chosen = list(ordered[:ceiling])
        used = set(chosen)
        groups = set()
        for j in ordered[ceiling:]:
            group = (rows[j], hand[j], combo[j], credit[j])
            if group not in groups and len(chosen) < width:
                chosen.append(j)
                used.add(j)
                groups.add(group)
        chosen.extend(j for j in ordered if len(chosen) < width and j not in used)
        pick = np.array(chosen, dtype=int)
        layers.append(
            Layer(
                batch.boards[pick],
                hand[pick],
                bank[pick],
                combo[pick],
                gen[pick],
                np.zeros(len(pick)),
                par[pick],
                batch.keys[pick],
                batch.effects[pick],
            )
        )
        work["depth"] = d + 1
    return (unfold(layers, 0) if len(layers) == horizon + 1 else []), dict(work)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("census", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-seed", type=int, default=2)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--horizons", nargs="+", type=int, default=[8, 10, 12, 14])
    a = p.parse_args()
    rules = shapes_and_kicks()
    eng = load_rollout()
    env = core()
    pin = read(a.census)
    games = {}
    for name, identity in pin["inputs"].items():
        path = a.census.parent.parent / name
        assert digest(path) == identity
        for g in read(path)["episodes"]:
            games[g["seed"]] = g, draw_positions(g, rules)
    rows = []
    for h in a.horizons:
        byseed = defaultdict(list)
        for r in pin["results"][str(h)]["capped"]:
            byseed[r[0]].append(r)
        for seed, candidates in byseed.items():
            candidates.sort(
                key=lambda r: (-(r[4] - r[2]), sha256(str(r).encode()).digest())
            )
            game, (roots, raw, cursors) = games[seed]
            for _, start, need, remaining, _ in candidates[: a.per_seed]:
                i = start - 1
                f = i + 35 - h
                _, board, bank, combo, pieces, _ = roots[f]
                root = dict(board=board, hold=pieces[1], bank=bank, combo=combo)
                path, work = search(
                    eng, root, raw[cursors[f] :], h, need, remaining, a.width
                )
                r = dict(seed=seed, start=start, horizon=h, work=work)
                if path:
                    assert (
                        replay(
                            env,
                            seed,
                            fixture(raw, 0, -1, -1),
                            raw,
                            [*game["trajectory"][:f], *path],
                            [0] * 40,
                            rules,
                        )
                        == i + 35
                    )
                    gen = sum(e["effect"][3] for e in [*game["trajectory"][i:f], *path])
                    bank_gain = path[-1]["effect"][0] - roots[i][2]
                    assert (
                        stock(path[-1]["board"]) == stock(roots[i][1])
                        and gen + bank_gain >= 42
                    )
                    r.update(
                        generated=gen,
                        bank_gain=bank_gain,
                        keys=[b["keys"] for b in path],
                    )
                rows.append(r)
                upper.cache_clear()
        print(h, len(rows), sum("keys" in r for r in rows), flush=True)
    output(
        a.out,
        dict(
            census_sha256=digest(a.census),
            width=a.width,
            per_seed=a.per_seed,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
