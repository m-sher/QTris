"""Locate the earliest required departure for 42-credit, non-PC five-bag play."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from chain_audit import shapes_and_kicks
from combo_refill_play import fixture
from known_book_keycheck import core
from pc10_early_pc5 import draw_positions, output, read, replay
from recurrent35 import stock
from retro_retile_closure import digest
from stock_neutral_finish import bind, step


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--horizons", nargs="+", type=int, default=[7, 8, 10, 12, 14])
    p.add_argument("--cap", type=int, default=25000)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh result path")
    env, rules = core(), shapes_and_kicks()
    results = {}
    games = [
        (g, draw_positions(g, rules))
        for src in args.traces
        for g in read(src)["episodes"]
    ]
    for h in args.horizons:
        fn = bind(args.library, h)
        stats = Counter()
        sample = []
        capped = []
        for game, (roots, raw, cursors) in games:
            t = game["trajectory"]
            for i in range(1, len(t) - 34):
                a = roots[i]
                first = t[i : i + 35 - h]
                if (
                    a[2] < 4
                    or not a[4][1]
                    or not any(a[1])
                    or any(not any(e["board"]) for e in first)
                ):
                    continue
                f = i + len(first)
                remaining = 14 - sum(e["effect"][2] for e in first)
                stats["prefixes"] += 1
                if remaining < 0:
                    stats["overspent"] += 1
                    continue
                earned = sum(e["effect"][3] for e in first) + roots[f][2] - a[2]
                public = h == 6 or (h == 7 and roots[f][-1].bit_count() == 1)
                status, (nodes, upper), path = step(
                    fn, roots[f], raw[cursors[f] :], remaining, 42 - earned, 0, args.cap
                )
                name = {-2: "supply", 0: "exhausted", 1: "witness", 2: "capped"}[status]
                stats[name] += 1
                if public:
                    stats["public_" + name] += 1
                if status == 2:
                    capped.append((game["seed"], i + 1, 42 - earned, remaining, upper))
                    continue
                if not path:
                    continue
                end = path[-1]
                generated = sum(e["effect"][3] for e in [*first, *path])
                bank = end["effect"][0] - a[2]
                assert stock(end["board"]) == stock(a[1]) and generated + bank >= 42
                assert (
                    replay(
                        env,
                        game["seed"],
                        fixture(raw, 0, -1, -1),
                        raw,
                        [*t[:f], *path],
                        [0] * 40,
                        rules,
                    )
                    == i + 35
                )
                sample.append(
                    dict(
                        seed=game["seed"],
                        start=i + 1,
                        branch=f + 1,
                        public=public,
                        need=42 - earned,
                        generated=generated,
                        bank=bank,
                        start_hold=a[4][1],
                        end_hold=end["hold"],
                        nodes=nodes,
                        keys=[e["keys"] for e in path],
                    )
                )
        results[h] = dict(counts=dict(stats), capped=capped, witnesses=sample)
        print(h, stats, flush=True)
    output(
        args.out,
        dict(
            inputs={s.name: digest(s) for s in args.traces},
            library=digest(args.library),
            node_cap=args.cap,
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
