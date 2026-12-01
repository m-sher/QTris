"""Follow an existing preserving public fallback from restored floor-pocket roots."""

from argparse import ArgumentParser
from gzip import compress, decompress
from pathlib import Path
import json

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from retro_reentry import load_rollout
from retro_rollout_helpers import fallback
from visible_survival_audit import core, real_replay


def run(game, lock, cap, engine, rules, env):
    tr = game["trajectory"]
    i = lock - 1
    before = tr[i - 1]
    board = before["board"]
    bank, combo = before["effect"][:2]
    oldbank = bank
    hand = tr[i]["pieces_before"][1]
    draws = tuple(map(PIECES.index, seed_draws(game["seed"], cap + 8)))
    cursor = i + int(bool(hand))
    assert (draws[cursor], hand, *draws[cursor + 1 : cursor + 6]) == tuple(
        tr[i]["pieces_before"]
    )
    moves = []
    gen = 0
    for current in range(i, cap):
        choice = fallback(engine, board, draws[cursor : cursor + 6], hand, bank, combo)
        if choice is None:
            break
        keys = choice["keys"]
        cursor += 1 + int(keys[0] == 1 and not hand)
        moves.append(choice)
        board, hand = choice["board"], choice["hold"]
        bank, combo, _, attack, _ = choice["effect"]
        gen += attack
    proof = real_replay(game, i, [m["keys"] for m in moves], rules, env)
    assert all(
        (r["board"], r["effect"], r["hold"]) == (m["board"], m["effect"], m["hold"])
        and not r["break_bank"]
        for r, m in zip(proof, moves, strict=True)
    )
    return dict(
        start=lock,
        stopped_after=i + len(moves),
        prefix_attack=sum(e["effect"][3] for e in tr[:i]),
        generated=gen,
        net_bank=payable(bank) - payable(oldbank),
        final_bank=bank,
        keys=[m["keys"] for m in moves],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--locks",
        type=int,
        nargs="+",
        default=[115, 119, 132, 134, 192, 204, 205, 206, 215, 222],
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output")
    g = next(
        g
        for g in json.loads(decompress(args.src.read_bytes()))["physical"]
        if g["own_death"]
    )
    engine = load_rollout()
    rules = shapes_and_kicks()
    env = core()
    rows = [run(g, lock, 512, engine, rules, env) for lock in args.locks]
    with args.out.open("xb") as f:
        f.write(
            compress(
                json.dumps(
                    dict(seed=g["seed"], cap=512, rows=rows), separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )


if __name__ == "__main__":
    main()
