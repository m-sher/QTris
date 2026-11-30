"""Find a compatible second ten-lock cycle for the verified endpoints."""

import json
from pathlib import Path

from tsd_pc2 import PIECES, find
from verify_cycles import native_enumerator, native_scorer, verify


def ending_bag(case):
    raw, phase = case["raw_draws"], case["possible_bag_phases"][0]
    left = "".join(sorted(raw[: 7 - phase]))
    for draw in raw:
        if not left:
            left = PIECES
        if draw not in left:
            raise ValueError("Incompatible draw at the bag boundary")
        left = left.replace(draw, "", 1)
    return left or PIECES


def main():
    source = Path(__file__).with_name("tsd_pc2.json")
    cases = json.loads(source.read_text())
    scorer, paths = native_scorer(), native_enumerator()
    results = {}
    for name, first in cases.items():
        if "moves" not in first:
            continue
        verified = verify(name, first, scorer, paths)
        opening = (verified["final_hold"], ending_bag(first))
        trials = []
        for setup_locks in (5, 6):
            second = find(30_000, setup_locks, fresh=False, opening=opening)
            trials.append(second)
            if "moves" not in second:
                continue
            follow_up = verify(name + " following", second, scorer, paths)
            results[name] = {
                "intermediate_hold": opening[0],
                "intermediate_bag_remaining": opening[1],
                "joined_draws": first["raw_draws"] + second["raw_draws"],
                "credited_total": (
                    verified["attack_plus_grown_bank"]
                    + follow_up["attack_plus_grown_bank"]
                ),
                "second_witness": second,
                "second_verified": follow_up,
            }
            break
        else:
            results[name] = {
                "intermediate_hold": opening[0],
                "intermediate_bag_remaining": opening[1],
                "trials": trials,
            }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
