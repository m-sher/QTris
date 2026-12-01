"""Compare pocket avoidance and an early shaft clear on common actual supply."""

from argparse import ArgumentParser
from gzip import compress, decompress
from pathlib import Path
import json

import numpy as np

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from floor_well_census import pocket
from mcts_pc_options import lock_keys
from retro_reentry import load_rollout
from visible_survival_audit import core, fast_holes, height, real_replay


def step(batch, k):
    return dict(
        board=batch.boards[k].tolist(),
        keys=lock_keys(batch.keys[k].tolist()),
        hold=int(batch.next_pieces[k, 1]),
        effect=batch.effects[k].tolist(),
    )


def matches(engine, game):
    t = game["trajectory"]
    seen = set()
    for i in range(1, len(t)):
        if len(seen) == 2:
            break
        b = t[i - 1]["board"]
        bank, combo = t[i - 1]["effect"][:2]
        e = t[i]
        a = e["board"]
        q = e["pieces_before"]
        if bank < 4 or not q[1] or e["effect"][0] < bank or e["effect"][4]:
            continue
        before, _ = pocket(b)
        after, _ = pocket(a)
        prevent = before < 3 <= after and "avoid" not in seen
        spend = before >= 4 and height(b) >= 12 and 1 in q[:2] and "spend" not in seen
        if not (prevent or spend):
            continue
        batch = engine.enumerate([b], [q], [bank], [combo])
        factual = dict(
            board=a,
            keys=lock_keys(e["keys"]),
            hold=e["pieces_after"][1],
            effect=e["effect"],
        )
        options = []
        for k, z in enumerate(batch.effects.tolist()):
            if z[-1]:
                continue
            w = tuple(batch.boards[k].tolist())
            if prevent:
                if (
                    z != factual["effect"]
                    or batch.next_pieces[k, 1] != factual["hold"]
                    or pocket(w)[0] >= 3
                    or height(w) > height(a)
                    or fast_holes(w) > fast_holes(tuple(a))
                ):
                    continue
            else:
                if (
                    z[0] >= bank
                    or z[2] < 3
                    or w[-1] == b[-1]
                    or fast_holes(w) > fast_holes(tuple(b)) + 2
                ):
                    continue
            options.append((batch.board_cost[k], tuple(batch.keys[k]), k))
        if options:
            _, _, j = min(options)
            label = "avoid" if prevent else "spend"
            seen.add(label)
            yield label, i, b, bank, combo, q, factual, step(batch, j)


def endpoint(engine, first, raw, bank, horizon):
    moves = [first]
    broke = int(first["effect"][0] < bank)
    while len(moves) < horizon and not moves[-1]["effect"][4]:
        d = len(moves)
        old = moves[-1]
        b = old["board"]
        last, c = old["effect"][:2]
        x = engine.enumerate(
            [b], [(raw[d], old["hold"], *raw[d + 1 : d + 6])], [last], [c]
        )
        if not len(x.effects):
            raise RuntimeError("No executable lock")
        bk, cb, _, atk, dead = x.effects.T
        rank = x.board_cost - 3 * atk - 0.6 * np.maximum(cb, 0)
        lengths = (x.keys != 11).sum(axis=1)
        # Native order breaks equal keys within equal-length alternatives.
        k = np.lexsort((np.arange(len(bk)), lengths, rank, bk < last, dead))[0]
        broke += int(bk[k] < last)
        moves.append(step(x, k))
    return moves, broke


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--horizon", type=int, default=96)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output")
    rules = shapes_and_kicks()
    env = core()
    engine = load_rollout()
    rows = []
    seen = set()
    for file in args.sources:
        blob = file.read_bytes()
        data = json.loads(decompress(blob) if file.suffix == ".gz" else blob)
        for arm, games in data.items():
            if (
                not isinstance(games, list)
                or not games
                or not isinstance(games[0], dict)
                or "trajectory" not in games[0]
            ):
                continue
            for g in games:
                for name, i, board, bank, combo, q, old, new in matches(engine, g):
                    identity = (name, g["seed"], i, tuple(board), tuple(q), bank, combo)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    cursor = i + 1
                    raw = tuple(
                        map(
                            PIECES.index,
                            seed_draws(g["seed"], cursor + args.horizon + 8),
                        )
                    )[cursor:]
                    assert (raw[0], q[1], *raw[1:6]) == tuple(q)
                    r = dict(
                        seed=g["seed"],
                        source=file.name,
                        arm=arm,
                        lock=i + 1,
                        name=name,
                        before_bank=bank,
                        branches={},
                    )
                    for label, move in (("factual", old), ("alternative", new)):
                        path, breaks = endpoint(engine, move, raw, bank, args.horizon)
                        check = real_replay(
                            g, i, [s["keys"] for s in path], rules, env, legal=False
                        )
                        assert all(
                            (x["board"], x["effect"], x["hold"])
                            == (y["board"], y["effect"], y["hold"])
                            for x, y in zip(path, check, strict=True)
                        )
                        last = path[-1]["effect"]
                        generated = sum(s["effect"][3] for s in path)
                        bank_end = 0 if last[4] else payable(last[0])
                        r["branches"][label] = dict(
                            locks=len(path),
                            death=bool(last[4]),
                            breaks=breaks,
                            generated=generated,
                            ending_payable=bank_end,
                            net_credit=generated + bank_end - payable(bank),
                            keys=[s["keys"] for s in path],
                        )
                    rows.append(r)
                    print(
                        name,
                        i + 1,
                        g["seed"],
                        {
                            k: (v["death"], v["locks"], v["net_credit"])
                            for k, v in r["branches"].items()
                        },
                        flush=True,
                    )
    with args.out.open("xb") as f:
        f.write(
            compress(
                json.dumps(
                    dict(horizon=args.horizon, rows=rows), separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )


if __name__ == "__main__":
    main()
