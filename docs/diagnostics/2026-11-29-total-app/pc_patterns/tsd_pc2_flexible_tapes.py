"""Test each possible full-double timing on archived ten-piece tapes from empty."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, payable, score, seed_draws, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import tiles
from terminal_tsd_pc2_atlas import Family, choices, played_keys, stock, unit


class Flexible:
    def __init__(self, atlas, rules):
        self.family = Family({"routes": []}, rules)
        paths = defaultdict(dict)
        for before, p, after, keys in atlas["pc"]:
            assert after == 0
            paths[before][(p,)] = (tuple(keys),)
        self.index = []
        for d, edges in enumerate(atlas["tsd"]):
            if d:
                previous = paths
                paths = defaultdict(dict)
                for before, p, after, keys in atlas["builds"][d - 1]:
                    for word, steps in previous[after].items():
                        paths[before].setdefault((p, *word), (tuple(keys), *steps))
            index = defaultdict(list)
            for before, p, after, keys in edges:
                assert p == 6 and before.bit_count() == 4 * (8 - d)
                for word, suffix in paths[after].items():
                    steps = (tuple(keys), *suffix)
                    assert max(map(len, steps)) <= 14
                    index[word].append((before, steps))
            self.index.append(index)
        self.by_bit = defaultdict(list)
        for p, masks in tiles(rules[0]).items():
            for m in masks:
                self.by_bit[m & -m].append((p, m))

    @lru_cache(maxsize=500000)
    def cover(self, gap, inventory):
        if not gap:
            return inventory == 0
        for p, m in self.by_bit[gap & -gap]:
            if (
                inventory & (15 * unit(p))
                and m & gap == m
                and self.cover(gap ^ m, inventory - unit(p))
            ):
                return True
        return False

    def prefix(self, target, raw, held, required_hand, inventory, origin):
        @lru_cache(maxsize=None)
        def visit(before, i, h, remain):
            if i == len(raw):
                return () if before == target and h == required_hand else None
            for p, hand, swap in choices(raw[i], h):
                if not remain & (15 * unit(p)):
                    continue
                left = remain - unit(p)
                for after, keys in self.family.build_moves(before, p).items():
                    if after & ~target or not self.cover(target ^ after, left):
                        continue
                    keys = played_keys(keys, swap)
                    if keys is None:
                        continue
                    rest = visit(after, i + 1, hand, left)
                    if rest is not None:
                        return (keys, *rest)
            return None

        return visit(origin, 0, held, inventory)

    def solve(self, d, raw, hold, origin=0, desired_hold=None):
        t = len(raw) - 2 - d
        if t < 0:
            return None
        available = stock((hold, *raw[:t]))
        for hand in sorted({hold, *raw[:t]}):
            inventory = available - unit(hand)
            for p, after_hand, t_swap in choices(raw[t], hand):
                if p != 6:
                    continue
                options = [((), (t_swap,), after_hand)]
                for active in raw[t + 1 :]:
                    options = [
                        ((*s, p), (*swaps, swap), new)
                        for s, swaps, h in options
                        for p, new, swap in choices(active, h)
                    ]
                for word, swaps, end_hold in options:
                    if desired_hold is not None and end_hold != desired_hold:
                        continue
                    for target, end in self.index[d][word]:
                        if origin & ~target or not self.cover(
                            target ^ origin, inventory
                        ):
                            continue
                        first = self.prefix(
                            target, raw[:t], hold, hand, inventory, origin
                        )
                        if first is None:
                            continue
                        trail = tuple(
                            played_keys(k, sw) for k, sw in zip(end, swaps, strict=True)
                        )
                        return dict(
                            keys=(*first, *trail), end_hold=end_hold, target=target
                        )
        return None


def check(solution, raw, hand, bank, combo, n, rules):
    board = [0] * 40
    generated = 0
    root_bank = bank
    for j, keys in enumerate(solution["keys"]):
        a = raw[j]
        p = hand if keys[0] == 1 else a
        if keys[0] == 1:
            hand = a
        board, lines, spin, _ = move_board(board, a, p, keys, rules)
        assert lines == (2 if j in (n, 9) else 0)
        if j == n:
            assert spin == 2 and any(board)
        if j == 9:
            assert not any(board)
        (bank, combo, attack), _, _ = score(
            lines, spin, lines and not any(board), bank, combo
        )
        generated += attack
    assert hand == solution["end_hold"] and generated == 11 and bank - root_bank == 2


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("atlas", "source", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose fresh output")
    atlas = json.loads(gzip.decompress(args.atlas.read_bytes()))
    src = json.loads(args.source.read_bytes())
    rules = shapes_and_kicks()
    solver = Flexible(atlas, rules)
    report = dict(
        atlas_sha256=sha256(args.atlas.read_bytes()).hexdigest(),
        source_sha256=sha256(args.source.read_bytes()).hexdigest(),
        arms={},
    )
    arms = ("episodes",) if "episodes" in src else ("selected", "paired_fit")
    for arm in arms:
        games = report["arms"][arm] = []
        for g in src[arm]:
            cursor = 0
            raw = tuple(PIECES.index(p) for p in seed_draws(g["seed"], g["locks"] + 12))
            rows = []
            for i, e in enumerate(g["trajectory"]):
                h = e["pieces_before"][1]
                word = raw[cursor : cursor + 10]
                assert e["pieces_before"] == [word[0], h, *word[1:6]]
                cursor += 1 + int(not h and e["keys"][0] == 1)
                if not h or not i or i + 10 > g["locks"]:
                    continue
                b, c = g["trajectory"][i - 1]["effect"][:2]
                if b < 4 or any(g["trajectory"][i - 1]["board"]):
                    continue
                options = {}
                for d in range(4):
                    sol = solver.solve(d, word, h)
                    if sol:
                        check(sol, word, h, b, c, 8 - d, rules)
                        options[9 - d] = sol
                factual = g["trajectory"][i : i + 10]
                credit = (
                    sum(e["effect"][3] for e in factual)
                    + payable(factual[-1]["effect"][0])
                    - payable(b)
                )
                rows.append(
                    dict(
                        lock=i + 1,
                        hold=h,
                        raw=word,
                        options=options,
                        factual_credit=credit,
                        factual_empty=not any(factual[-1]["board"]),
                    )
                )
            games.append(dict(seed=g["seed"], entries=rows))
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
            tmp.replace(args.output)
            print(
                arm,
                g["seed"],
                len(rows),
                sum(bool(r["options"]) for r in rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
