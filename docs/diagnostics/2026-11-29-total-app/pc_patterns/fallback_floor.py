"""Measure access to the bottom row during clean fallback play."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import reduce
from hashlib import sha256
import json
from operator import or_
from pathlib import Path

from chain_audit import FULL, landing, payable, score, shapes_and_kicks


def floor_geometry(board):
    open_floor = FULL ^ board[-1]
    buried = open_floor & reduce(or_, board[:-1], 0)
    if not buried:
        return "open"
    # Flood the empty cells that share an edge with air above the stack.
    reachable = [FULL] + [0] * len(board)
    empty = [FULL, *(FULL ^ row for row in board)]
    while True:
        changed = False
        for i in range(1, len(empty)):
            current = reachable[i]
            expanded = current | (current << 1) | (current >> 1) | reachable[i - 1]
            if i + 1 < len(empty):
                expanded |= reachable[i + 1]
            updated = expanded & empty[i]
            changed |= updated != current
            reachable[i] = updated
        if not changed:
            return "sealed" if open_floor & ~reachable[-1] else "overhang"


def episode(game, rules):
    board = [0] * 40
    bank = combo = -1
    floor_age = 0
    rows = []
    for e in game["trajectory"]:
        a, h, pv = e["pieces_before"][:3]
        keys = e["keys"][: e["keys"].index(10) + 1]
        swap = keys[0] == 1
        block = (h or pv) if swap else a
        pose, cells = landing(board, block, keys[int(swap) :], rules)
        filled = board.copy()
        for y, x in cells:
            filled[y] |= 1 << x
        lines = filled.count(FULL)
        after = [0] * lines + [r for r in filled if r != FULL]
        counts = score(lines, pose[-1], not any(after), bank, combo)[0]
        b, c, attack = counts
        assert after == e["board"] and e["effect"] == [b, c, lines, attack, 0]
        cleared_floor = filled[-1] == FULL
        pc = not any(after)
        height = sum(bool(r) for r in board)
        stock = sum(r.bit_count() for r in board)
        mature_fallback = bool(
            bank >= 4 and h and height and e["decision_reason"] == "anytime_mcts"
        )
        rows.append(
            dict(
                geometry=floor_geometry(board[-height:]) if height else "empty",
                stock=stock,
                floor_age=floor_age,
                height=height,
                eligible=mature_fallback,
                cleared_floor=cleared_floor,
                pc=pc,
                credit=attack + payable(b) - payable(bank),
            )
        )
        if cleared_floor or not height:
            floor_age = 0
        else:
            floor_age += 1
        bank, combo, board = b, c, after
    return rows


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    raw = args.source.read_bytes()
    d = json.loads(raw)
    result = dict(source=sha256(raw).hexdigest(), horizon=30, arms={})
    rules = shapes_and_kicks()
    for arm in d["arms"]:
        if arm not in d:
            continue
        by_seed = {}
        for g in d[arm]:
            assert not (g["censored"] or g["own_death"] or g["breaks"])
            trace = episode(g, rules)
            stat = defaultdict(Counter)
            for i, r in enumerate(trace[:-29]):
                if not r["eligible"]:
                    continue
                tail = trace[i : i + 30]
                endpoint = g["trajectory"][i + 29]["board"]
                ending_cells = sum(b.bit_count() for b in endpoint)
                obs = dict(
                    roots=1,
                    floor6=any(z["cleared_floor"] for z in tail[:6]),
                    floor15=any(z["cleared_floor"] for z in tail[:15]),
                    pcs30=any(z["pc"] for z in tail),
                    target_credits=sum(z["credit"] for z in tail),
                    end_stock=ending_cells,
                    start_stock=r["stock"],
                )
                for tag in (
                    r["geometry"],
                    f"{r['geometry']}/h{min(7, r['height'])}",
                    f"{r['geometry']}/age{min(3, r['floor_age'] // 10)}",
                ):
                    stat[tag].update(obs)
            by_seed[g["seed"]] = stat
        result["arms"][arm] = by_seed
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
