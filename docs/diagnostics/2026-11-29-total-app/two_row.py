"""Measure the supply of two-line perfect-clear tilings in a seven-bag stream."""

from collections import Counter
from itertools import combinations
from random import Random
from functools import cache

SHAPES = {
    "I": ("1111",),
    "J": ("100", "111"),
    "L": ("001", "111"),
    "S": ("011", "110"),
    "Z": ("110", "011"),
    "O": ("11", "11"),
    "T": ("010", "111"),
}
FULL = (1 << 20) - 1
options = []
for key, grid in SHAPES.items():
    cells = {
        (r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v == "1"
    }
    seen = set()
    for _ in range(4):
        if max(r for r, c in cells) < 2:
            for x in range(10 - max(c for r, c in cells)):
                for y in range(2 - max(r for r, c in cells)):
                    mask = sum(1 << ((r + y) * 10 + c + x) for r, c in cells)
                    if mask not in seen:
                        options.append((key, mask))
                    seen.add(mask)
        cells = {(-c, r) for r, c in cells}
        y = min(r for r, c in cells)
        x = min(c for r, c in cells)
        cells = {(r - y, c - x) for r, c in cells}
covers = [[t for t in options if (t[1] >> i) & 1] for i in range(20)]
counts = Counter()


def fill(mask, parts):
    if mask == FULL:
        counts["".join(sorted(parts))] += 1
        return
    rem = FULL ^ mask
    for key, cells in covers[(rem & -rem).bit_length() - 1]:
        if not cells & mask:
            fill(mask | cells, parts + key)


fill(0, "")


def multisets(inventory):
    return {"".join(sorted(s)) for s in combinations(inventory, 5)}


@cache
def ability(six):
    return any(key in counts for key in multisets(six))


print("tilings", sum(counts.values()), "piece multisets", len(counts))
print(
    "first bag by six unique visible",
    [(key, ability("".join(sorted(set(SHAPES) - {key})))) for key in SHAPES],
)
rng = Random(4141)
pieces = list(SHAPES)
stream = "".join("".join(rng.sample(pieces, 7)) for _ in range(14000))
print(
    "upper bound on five-piece blocks after initial: choose any five of five drawn and held piece"
)
possible = Counter()
for i in range(5, len(stream) - 5, 5):
    options_5 = stream[i : i + 5]
    holds = [h for h in pieces if ability("".join(sorted(options_5 + h)))]
    possible[len(holds)] += 1
print(sorted(possible.items()))
states = {""}
successful = 0
for i in range(0, len(stream) - 6, 5):
    if i == 0:
        group = stream[:6]
        states = {
            group[j]
            for j in range(6)
            if "".join(sorted(group[:j] + group[j + 1 :])) in counts
        }
    else:
        draws = stream[i + 1 : i + 6]
        next_states = set()
        for held in states:
            g = held + draws
            next_states |= {
                g[j] for j in range(6) if "".join(sorted(g[:j] + g[j + 1 :])) in counts
            }
        states = next_states
    if not states:
        break
    successful += 1
print(
    "consecutive perfect blocks on one stream before geometrically impossible",
    successful,
)
