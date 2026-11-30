"""Identify distinct longer empty-to-empty routes on saved public game trajectories."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from chain_audit import FULL, landing, payable, score, shapes_and_kicks


def lifted_tiles(trace, bank, combo, rules):
    height = 2 * len(trace) // 5
    rows = [0] * 40
    original_rows = list(range(40))
    tiles = []
    attack = 0
    for event in trace:
        active, held, next_piece = event["pieces_before"][:3]
        keys = event["keys"][: event["keys"].index(10) + 1]
        swap = keys[0] == 1
        played = (held or next_piece) if swap else active
        pose, cells = landing(rows, played, keys[int(swap) :], rules)
        tiles.append(
            (played, sum(1 << (10 * (39 - original_rows[y]) + x) for y, x in cells))
        )
        for y, x in cells:
            rows[y] |= 1 << x
        keep = [i for i, row in enumerate(rows) if row != FULL]
        n = 40 - len(keep)
        # Empty rows inserted at the top can never be part of this low rectangle.
        original_rows = [-1] * n + [original_rows[i] for i in keep]
        rows = [0] * n + [rows[i] for i in keep]
        (b, c, a), _, _ = score(n, pose[-1], bool(n and not any(rows)), bank, combo)
        if b < bank or [b, c, n, a, 0] != event["effect"] or event["board"] != rows:
            raise ValueError("Unverified route")
        attack += a
        bank, combo = b, c
    if any(rows) or sum(bits for _, bits in tiles) != (1 << (10 * height)) - 1:
        raise ValueError("Lifted placements do not cover the empty-to-empty rectangle")
    return tuple(sorted(tiles)), attack


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("exclude", type=Path, nargs=2)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    banned = {
        g["seed"] for f in args.exclude for g in json.loads(f.read_bytes())["episodes"]
    }
    rules = shapes_and_kicks()
    seen = set()
    bylength = defaultdict(lambda: defaultdict(list))
    totals = Counter()
    for path in sorted(args.directory.glob("public*.json")):
        x = json.loads(path.read_bytes())
        if not isinstance(x, dict) or x.get("pressure"):
            continue
        for g in x.get("episodes", []):
            if (
                not isinstance(g, dict)
                or not g.get("trajectory")
                or g["seed"] in banned
                or g.get("breaks")
                or g.get("own_death")
                or g.get("pressure")
            ):
                continue
            trace = g["trajectory"]
            last = 0
            for i, e in enumerate(trace, 1):
                if any(e["board"]):
                    continue
                n = i - last
                segment = trace[last:i]
                begin = last
                last = i
                if n not in (15, 20, 25, 30) or not begin:
                    continue
                bank, combo = trace[begin - 1]["effect"][:2]
                if bank < 4:
                    continue
                identity = (g["seed"], begin, tuple(tuple(s["keys"]) for s in segment))
                if identity in seen:
                    continue
                seen.add(identity)
                shape, attack = lifted_tiles(segment, bank, combo, rules)
                earned = attack + payable(e["effect"][0]) - payable(bank)
                bylength[n][shape].append(
                    dict(
                        seed=g["seed"],
                        start=begin + 1,
                        credit=earned,
                        attack=attack,
                        source=path.name,
                    )
                )
                totals[n] += 1
    output = {}
    for n, families in bylength.items():
        output[n] = [
            dict(tiles=shape, routes=routes)
            for shape, routes in sorted(families.items())
        ]
        print(
            n,
            totals[n],
            "shapes",
            len(families),
            "seeds",
            len({r["seed"] for routes in families.values() for r in routes}),
            "profitable shapes",
            sum(
                any(r["credit"] >= 1.2 * n for r in routes)
                for routes in families.values()
            ),
            flush=True,
        )
    with args.out.open("x") as f:
        json.dump(
            dict(excluded_seeds=sorted(banned), cycles=output), f, separators=(",", ":")
        )


if __name__ == "__main__":
    main()
