"""Schedule two four-clear bursts from public full bags in a geometry relaxation."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import permutations
import json
from pathlib import Path


PIECES = "IJLOSTZ"
PATTERNS = ("B", "S", "X")


def schedules(pattern, final_build):
    """Place the requested clears, optionally reserving the final lock for a build."""
    stop = 7 - int(final_build)
    for i in range(stop):
        if pattern == "B":
            if i + 4 <= stop:
                yield "." * i + "NNND" + "." * (3 - i)
        elif pattern == "S":
            yield "." * i + "T" + "." * (6 - i)
        else:
            for j in range(stop):
                if abs(i - j) > 1:
                    yield "".join(
                        "T" if k == i else "N" if k == j else "." for k in range(7)
                    )


def witness(bag, initial_hold, pattern, final_build):
    # The same symbols stand for a full T-spin single (T) or double (D),
    # a non-T difficult single (N), and a non-clearing placement (.).
    for target in schedules(pattern, final_build):
        states = {initial_hold: ""}
        for draw, event in zip(bag, target, strict=True):
            nxt = {}
            for held, flags in states.items():
                for piece, end, key in ((draw, held, "0"), (held, draw, "1")):
                    if event in "TD" and piece != "T":
                        continue
                    if event == "N" and piece in "OT":
                        continue
                    if event == "." and piece == "T":
                        continue
                    nxt.setdefault(end, flags + key)
            states = nxt
            if not states:
                break
        if initial_hold in states:
            return target, states[initial_hold]
    return None


def solve(counts):
    @cache
    def chance(bags, bursts, singles, extra):
        if not bags:
            return Fraction(bursts == singles == extra == 0)
        result = Fraction()
        for mask, multiplicity in counts.items():
            best = Fraction()
            for bit, remaining in enumerate((bursts, singles, extra)):
                if not remaining or not mask & (1 << bit):
                    continue
                following = [bursts, singles, extra]
                following[bit] -= 1
                best = max(best, chance(bags - 1, *following))
            result += multiplicity * best
        return result / sum(counts.values())

    return chance(5, 2, 2, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    reports = {}
    # I/J/L/S/Z have identical capabilities in this geometry relaxation.
    # Permuting their names preserves the live queue and hold transition rules.
    for final_build, seam in [(True, "neutral"), (False, "carry")]:
        reports[seam] = {}
        for held in "IOT":
            counts = Counter()
            examples = {}
            for bag in permutations(PIECES):
                routes = {p: witness(bag, held, p, final_build) for p in PATTERNS}
                mask = sum(1 << i for i, p in enumerate(PATTERNS) if routes[p])
                counts[mask] += 1
                examples.setdefault(mask, dict(bag="".join(bag), routes=routes))
            probability = solve(counts)
            reports[seam][held] = dict(
                public_bag_masks=dict(counts),
                examples=examples,
                five_bag_success=str(probability),
                probability=float(probability),
            )
            print(seam, held, counts, probability, float(probability), flush=True)
    args.out.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
