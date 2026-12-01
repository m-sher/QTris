"""Bound the public chance of supplying eight builds, a full T double and a PC double."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from retro_book import revealed
from terminal_tsd_pc2 import tiles


UNIT = (0, *(1 << (4 * (p - 1)) for p in range(1, 8)))


def inventories(catalog):
    options = defaultdict(list)
    for p, masks in tiles(shapes_and_kicks()[0]).items():
        for t in masks:
            options[t & -t].append((p, t))

    @lru_cache(maxsize=None)
    def covers(mask):
        if not mask:
            return {0: 1}
        out = Counter()
        for p, tile in options[mask & -mask]:
            if tile & mask != tile:
                continue
            for inv, n in covers(mask ^ tile).items():
                out[inv + UNIT[p]] += n
        return out

    permitted = defaultdict(set)
    counts = {}
    live = total = 0
    for x in catalog["routes"]:
        m, pc = x["before"], x["piece"]
        stocks = covers(m)
        permitted[pc].update(stocks)
        counts[m] = sum(stocks.values())
    live = sum(n > 0 for n in counts.values())
    total = sum(counts.values())
    return permitted, dict(
        targets=len(counts),
        tileable=live,
        typed_covers=total,
        typed_supplies={k: len(v) for k, v in permitted.items()},
    )


def evaluator(supplies):
    def terminal(raw, available, initial):
        counts = UNIT[initial] + sum(UNIT[p] for p in raw[:8])
        t, final = raw[8:]
        for held in available:
            if t == 6:
                ends = (held, final)
            elif held == 6:
                ends = (t, final)
            else:
                continue
            if any(counts - UNIT[held] in supplies.get(p, ()) for p in ends):
                return True
        return False

    def bounds(six, rem, initial):
        @lru_cache(maxsize=None)
        def solve(raw, mask, hand):
            if len(raw) == 10:
                return int(terminal(raw, {hand, *raw[4:8]}, initial))
            i = len(raw) - 6
            legal = mask or 127
            choices = [p for p in range(1, 8) if legal & (1 << (p - 1))]
            return max(
                sum(solve(raw + (p,), legal ^ (1 << (p - 1)), h) for p in choices)
                for h in {hand, raw[i]}
            )

        def full(raw, mask):
            if len(raw) == 10:
                return int(terminal(raw, {initial, *raw[:8]}, initial)), 1
            legal = mask or 127
            sums = [
                full(raw + (p,), legal ^ (1 << (p - 1)))
                for p in range(1, 8)
                if legal & (1 << (p - 1))
            ]
            return sum(x for x, _ in sums), sum(n for _, n in sums)

        top, n = full(six, rem)
        public = solve(six, rem, initial)
        assert public <= top <= n
        return public, top, n

    return lru_cache(maxsize=2048)(bounds), terminal


def roots(game, bounds, terminal):
    raw = tuple(PIECES.index(p) for p in seed_draws(game["seed"], game["locks"] + 12))
    t = game["trajectory"]
    cursor = 0
    result = []
    for i, e in enumerate(t):
        hold = e["pieces_before"][1]
        if (
            i
            and i + 10 <= len(t)
            and hold
            and t[i - 1]["effect"][0] >= 4
            and not any(t[i - 1]["board"])
        ):
            bank = t[i - 1]["effect"][0]
            six = raw[cursor : cursor + 6]
            assert e["pieces_before"] == [six[0], hold, *six[1:]]
            rem = revealed(0, raw[: cursor + 6])
            pub, oracle, n = bounds(six, rem, hold)
            order = raw[cursor : cursor + 10]
            supply = terminal(order, {hold, *order[:8]}, hold)
            section = t[i : i + 10]
            last = section[-1]
            credit = (
                sum(x["effect"][3] for x in section)
                + payable(last["effect"][0])
                - payable(bank)
            )
            pc = not any(last["board"])
            result.append(
                dict(
                    lock=i + 1,
                    public_mass=pub,
                    hindsight_mass=oracle,
                    worlds=n,
                    tape_support=supply,
                    played_pc=pc,
                    played_credit=credit,
                )
            )
        cursor += 1 + int(e["keys"][0] == 1 and not hold)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    catalog = json.loads(args.catalog.read_bytes())
    stocks, stats = inventories(catalog)
    bounds, terminal = evaluator(stocks)
    out = dict(
        catalog_sha256=sha256(args.catalog.read_bytes()).hexdigest(),
        covers=stats,
        sources={},
    )
    for path in args.sources:
        payload = path.read_bytes()
        data = json.loads(payload)
        dest = dict(sha256=sha256(payload).hexdigest(), arms={})
        out["sources"][path.name] = dest
        for arm in ("episodes",) if "episodes" in data else ("selected", "paired_fit"):
            rows = [
                dict(seed=g["seed"], entries=roots(g, bounds, terminal))
                for g in data[arm]
            ]
            dest["arms"][arm] = rows
            e = [r for g in rows for r in g["entries"]]
            print(
                path.stem,
                arm,
                len(e),
                [
                    (k, float(sum(Fraction(r[k], r["worlds"]) for r in e) / len(e)))
                    for k in ("public_mass", "hindsight_mass")
                ],
                sum(r["tape_support"] for r in e),
                flush=True,
            )
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
