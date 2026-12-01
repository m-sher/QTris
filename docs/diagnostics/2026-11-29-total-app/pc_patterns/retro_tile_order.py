"""Rank possible setup locks by the number of public draws admitting a static tiling."""

from functools import cache, lru_cache

from tsd_pc2 import PIECES, tiles


@cache
def placements(height):
    by_first = [[] for _ in range(10 * height)]
    for tile in tiles(height):
        mask = tile.occupancy
        by_first[(mask & -mask).bit_length() - 1].append(
            (mask, 1 << (4 * PIECES.index(tile.piece)))
        )
    return by_first


@lru_cache(maxsize=100_000)
def covers(gaps, stock, height):
    if not gaps:
        return True
    for mask, unit in placements(height)[(gaps & -gaps).bit_length() - 1]:
        if (
            mask & gaps == mask
            and stock & (15 * unit)
            and covers(gaps ^ mask, stock - unit, height)
        ):
            return True
    return False


def rank_children(children, visible, reveals):
    tail = sum(1 << (4 * (p - 1)) for p in visible[1:])
    ratings = []
    for child in children:
        cells = sum(x.bit_count() for x in child.board)
        height = (cells + 24) // 10
        bits = sum(
            row << (10 * i) for i, row in enumerate(reversed(child.board[-height:]))
        )
        gaps = ((1 << (10 * height)) - 1) ^ bits
        stock = tail + (1 << (4 * (child.hold - 1)))
        feasible = [
            r for r in reveals if covers(gaps, stock + (1 << (4 * (r - 1))), height)
        ]
        ratings.append((child, feasible))
    return sorted(
        ratings,
        key=lambda item: (
            -len(item[1]),
            -item[0].attack,
            item[0].cost,
            item[0].first_rank,
        ),
    )
