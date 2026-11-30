"""Count new-bag suffixes covered by direct-drop PC2 after each fixed TSD setup."""

from collections import defaultdict
from functools import cache
from itertools import permutations
import json
from pathlib import Path

from tsd_pc2 import PIECES, pc_suffixes, tiles


@cache
def piece_orders(raw, hold):
    if not raw:
        return frozenset({""})
    active, remaining = raw[0], raw[1:]
    result = {active + suffix for suffix in piece_orders(remaining, hold)}
    if hold != active:
        result |= {hold + suffix for suffix in piece_orders(remaining, active)}
    return frozenset(result)


def main():
    verified = json.loads(Path(__file__).with_name("verified.json").read_text())
    options = defaultdict(list)
    for tile in tiles(2):
        options[tile.piece].append(tile)
    results = {}
    for name, fixed_draws, hold, unknown, chance_to_reach in (
        ("5,False", "", "J", 4, 1),
        ("6,False", "Z", "O", 2, 0.5),
    ):
        tsd = next(event for event in verified[name]["events"] if event["attack"] == 5)
        rows = tsd["bottom_four_masks"]
        mask = rows[-2] << 10 | rows[-1]
        closing_orders = pc_suffixes(mask, "", options, repeats=True)
        geometric_orders = pc_suffixes(mask, "", options, direct=False, repeats=True)
        supply = ["".join(draws) for draws in permutations(PIECES, unknown)]
        hits = [
            draws
            for draws in supply
            if closing_orders.keys() & piece_orders(fixed_draws + draws, hold)
        ]
        tiling_hits = [
            draws
            for draws in supply
            if geometric_orders.keys() & piece_orders(fixed_draws + draws, hold)
        ]
        results[name] = {
            "mid_cycle_hold": hold,
            "fixed_current_bag_end": fixed_draws,
            "conditional_direct_drop_orders": len(closing_orders),
            "fresh_ordered_prefixes": len(supply),
            "covered_prefixes": len(hits),
            "bottom_two_row_static_cover_prefixes": len(tiling_hits),
            "conditional_after_fixed_tsd": len(hits) / len(supply),
            "conditional_at_matching_public_cycle_start": (
                chance_to_reach * len(hits) / len(supply)
            ),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
