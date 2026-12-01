"""Check the supply model by trying every hold/no-hold sequence for every bag."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from math import comb
from pathlib import Path

import numpy as np

from chain_audit import PIECES


def census(bags, held, stop):
    counts = np.zeros(len(bags), dtype=np.int8)
    for mask in range(128):
        hand = np.full(len(bags), held, dtype=np.int8)
        played = bags.copy()
        for lock in range(7):
            if mask & (1 << lock):
                played[:, lock], hand = hand, bags[:, lock]
        terminal = hand == held
        t = played[:, :stop] == PIECES.index("T")
        mini = (played[:, :stop] != PIECES.index("O")) & ~t
        burst = np.any(t[:, 3:] & mini[:, 2:-1] & mini[:, 1:-2] & mini[:, :-3], axis=1)
        extra = np.zeros(len(bags), dtype=bool)
        for i in range(stop):
            for j in range(i + 2, stop):
                extra |= (t[:, i] & mini[:, j]) | (mini[:, i] & t[:, j])
        counts |= terminal * (burst.astype(np.int8) + 2 * t.any(axis=1) + 4 * extra)
    return Counter(counts.tolist())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    raw = args.receipt.read_bytes()
    report = json.loads(raw)
    bags = np.array(list(permutations(range(1, 8))), dtype=np.int8)
    for seam, stop in [("neutral", 6), ("carry", 7)]:
        for letter in "IOT":
            counts = census(bags, PIECES.index(letter), stop)
            recorded = report[seam][letter]
            assert counts == {
                int(k): v for k, v in recorded["public_bag_masks"].items()
            }
            assert set(counts) <= {0, 6, 7}
            # A bag admitting the four-clear sequence also admits either other job.
            # Take the first two such bags, use X on one other bag and S on the rest.
            wins = sum(
                comb(5, k) * counts[7] ** k * counts[6] ** (5 - k) for k in range(2, 6)
            )
            assert Fraction(wins, 5040**5) == Fraction(recorded["five_bag_success"])
    print("Verified six censuses and five-bag probabilities", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
