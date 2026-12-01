"""Track lodged floor pockets under consecutive single-gap rows on real keys."""

from argparse import ArgumentParser
from gzip import compress, decompress
from pathlib import Path
from hashlib import sha256
import json

from chain_audit import FULL, landing, score, shapes_and_kicks


def pocket(board):
    lower, cap = board[-1], board[-2]
    gap = FULL ^ cap
    if not lower or lower & gap or gap.bit_count() != 1 or (FULL ^ lower) == gap:
        return 0, None
    depth = 0
    for row in reversed(board[:-1]):
        if row != cap:
            break
        depth += 1
    return depth, gap.bit_length() - 1


def trace(game, rules):
    board = [0] * 40
    bank = combo = -1
    events = []
    for i, e in enumerate(game["trajectory"]):
        start_bank = bank
        active, hand, preview = e["pieces_before"][:3]
        keys = e["keys"][: e["keys"].index(10) + 1]
        swap = keys[0] == 1
        kind = (hand or preview) if swap else active
        pose, cells = landing(board, kind, keys[int(swap) :], rules)
        filled = board.copy()
        for y, x in cells:
            filled[y] |= 1 << x
        lines = filled.count(FULL)
        after = [0] * lines + [row for row in filled if row != FULL]
        bank, combo, generated = score(lines, pose[-1], not any(after), bank, combo)[0]
        assert (
            after == e["board"] and [bank, combo, lines, generated] == e["effect"][:4]
        )
        depth, col = pocket(board)
        events.append(
            dict(
                lock=i + 1,
                depth=depth,
                col=col,
                height=sum(bool(r) for r in board),
                cells=sum(r.bit_count() for r in board),
                turnover=filled[-1] == FULL,
                active=start_bank >= 4,
                died=bool(e["effect"][-1]),
                b2b_break=bank < start_bank,
            )
        )
        board = after
    return events


def summarize(game, rules):
    events = trace(game, rules)
    roots = []
    for threshold in (2, 3, 4):
        seen = False
        for idx, e in enumerate(events):
            eligible = e["depth"] >= threshold and e["active"]
            if eligible and not seen:
                tail = events[idx:]
                until = next((i + 1 for i, s in enumerate(tail) if s["turnover"]), None)
                roots.append(
                    dict(
                        threshold=threshold,
                        start=e["lock"],
                        height=e["height"],
                        column=e["col"],
                        max_height_48=max(s["height"] for s in tail[:48]),
                        floor_clear_in=until,
                        observed=len(tail),
                        death_in=len(tail) if game["own_death"] else None,
                    )
                )
                seen = True
            if e["turnover"]:
                seen = False
    return dict(
        seed=game["seed"],
        locks=len(events),
        death=game["own_death"],
        breaks=game["breaks"],
        pockets=roots,
        max_depth=max(e["depth"] for e in events),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output")
    rules = shapes_and_kicks()
    result = {}
    for path in args.sources:
        blob = path.read_bytes()
        data = json.loads(decompress(blob) if path.suffix == ".gz" else blob)
        arms = [
            name
            for name, g in data.items()
            if isinstance(g, list)
            and g
            and isinstance(g[0], dict)
            and "trajectory" in g[0]
        ]
        assert arms
        stats = {arm: [summarize(g, rules) for g in data[arm]] for arm in arms}
        result[path.name] = dict(sha256=sha256(blob).hexdigest(), arms=stats)
    with args.out.open("xb") as f:
        f.write(compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
