"""Find one four-row TSD and PC2 cycle using static tilings and executable drops."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import permutations
import json

# QTris orientation masks in 4x4 SRS coordinates, from the top.
ORIENTATIONS = {
    "I": ((0, 15, 0, 0), (4, 4, 4, 4), (0, 0, 15, 0), (2, 2, 2, 2)),
    "J": ((1, 7, 0), (6, 2, 2), (0, 7, 4), (2, 2, 3)),
    "L": ((4, 7, 0), (2, 2, 6), (0, 7, 1), (3, 2, 2)),
    "O": ((6, 6),) * 4,
    "S": ((6, 3, 0), (2, 6, 4), (0, 6, 3), (1, 3, 2)),
    "T": ((2, 7, 0), (2, 6, 2), (0, 7, 2), (2, 3, 2)),
    "Z": ((3, 6, 0), (4, 6, 2), (0, 3, 6), (2, 3, 1)),
}
PIECES = "IJLOSTZ"
FULL_ROW = 1023
FLOOR_ROWS = (1 << 20) - 1
REGION_ROWS = (1 << 40) - 1
CW, CCW, SOFT, HARD = 6, 7, 9, 10
LEFT, RIGHT = 2, 3


@dataclass(frozen=True)
class Tile:
    piece: str
    rotation: int
    col: int
    anchor: int
    occupancy: int

    @property
    def descriptor(self):
        return [0, self.rotation, self.col, self.anchor, 0]


@cache
def cells(piece, rotation):
    return tuple(
        (r, x)
        for r, row in enumerate(ORIENTATIONS[piece][rotation])
        for x in range(4)
        if row & (1 << x)
    )


def tiles(height):
    seen = set()
    for piece in PIECES:
        for rotation in range(4):
            footprint = cells(piece, rotation)
            bottom = max(r for r, _ in footprint)
            left = min(x for _, x in footprint)
            furthest = max(x for _, x in footprint) - left
            tallest = bottom - min(r for r, _ in footprint)
            for col in range(10 - furthest):
                for floor in range(height - tallest):
                    mask = sum(
                        1 << (10 * (floor + bottom - r) + col + x - left)
                        for r, x in footprint
                    )
                    if (piece, mask) in seen:
                        continue
                    seen.add((piece, mask))
                    yield Tile(piece, rotation, col, 39 - floor - bottom, mask)


def drop_reaches(mask, tile):
    above = tile.occupancy
    while above < REGION_ROWS:
        above <<= 10
        if above & mask:
            return False
    resting = tile.anchor + max(r for r, _ in cells(tile.piece, tile.rotation))
    return resting == 39 or bool((tile.occupancy >> 10) & mask)


def no_full_row(board):
    return all((board >> y) & FULL_ROW != FULL_ROW for y in (0, 10, 20, 30))


def kicks(rot):
    direction = 1 if rot == 1 else -1
    return ((0, 0), (0, direction), (1, direction), (-2, 0), (-2, direction))


def t_pose_fits(mask, row, x, rot):
    for dr, dx in cells("T", rot):
        y, col = 39 - row - dr, x + dx
        if y < 0 or not 0 <= col < 10 or (mask >> (10 * y + col)) & 1:
            return False
    return True


def t_spin_keys(mask, center):
    roof = ((mask >> 20) & FULL_ROW) & ((1 << (center - 1)) | (1 << (center + 1)))
    if not roof:
        return None
    for before in (1, 3):
        for start_x in range(-1, 10):
            if not t_pose_fits(mask, 17, start_x, before):
                continue
            row = 17
            while t_pose_fits(mask, row + 1, start_x, before):
                row += 1
            for dr, dx in kicks(before):
                dest = row + dr, start_x + dx
                if not t_pose_fits(mask, *dest, 2):
                    continue
                if dest == (37, center - 1):
                    tap = RIGHT if start_x >= 3 else LEFT
                    rotate = CW if before == 1 else CCW
                    return [0, rotate, *([tap] * abs(start_x - 3)), SOFT, rotate, HARD]
                break
    return None


def direct_keys(tile):
    x = tile.col - min(c for _, c in cells(tile.piece, tile.rotation))
    tap = RIGHT if x >= 3 else LEFT
    turn = ([], [CW], [8], [CCW])[tile.rotation]
    return [0, *turn, *([tap] * abs(x - 3)), HARD]


def build_orders(placements):
    for route in permutations(placements):
        mask = 0
        for tile in route:
            if not drop_reaches(mask, tile):
                break
            mask |= tile.occupancy
        else:
            yield route


def pc_suffixes(residual, mandatory, options, direct=True, repeats=False):
    @cache
    def search(mask, remaining, stage):
        if mask == FLOOR_ROWS:
            return {"": ()}
        fixed = mandatory and stage == 0
        names = mandatory if fixed else sorted(set(remaining))
        completions = {}
        for key in names:
            for tile in options[key]:
                if tile.occupancy & mask or (direct and not drop_reaches(mask, tile)):
                    continue
                after = mask | tile.occupancy
                if after != FLOOR_ROWS and not no_full_row(after):
                    continue
                rest = remaining if fixed else remaining.replace(key, "", 1)
                for suffix, route in search(after, rest, stage + 1).items():
                    completions.setdefault(key + suffix, (tile, *route))
        return completions

    return search(residual, PIECES * (2 if repeats else 1), 0)


def possible_phases(draws):
    for remaining in range(1, 8):
        pieces = [draws[:remaining]]
        pieces.extend(draws[i : i + 7] for i in range(remaining, len(draws), 7))
        if all(len(set(bag)) == len(bag) for bag in pieces):
            yield 7 - remaining


@cache
def with_hold(locks, opening):
    @cache
    def match(i, hold, remaining, boundary):
        if i == len(locks):
            return ()
        desired = locks[i]
        choices = PIECES if i == boundary else (remaining or PIECES)
        if desired in choices:
            suffix = match(i + 1, hold, choices.replace(desired, ""), boundary)
            if suffix is not None:
                return ((desired, False), *suffix)
        if hold == desired:
            for raw in choices.replace(desired, ""):
                suffix = match(i + 1, raw, choices.replace(raw, ""), boundary)
                if suffix is not None:
                    return ((raw, True), *suffix)
        return None

    if opening is not None:
        hold, remaining = opening
        route = match(0, hold, remaining, -1)
        if route is not None:
            return hold, route, 7 - len(remaining)
        return None
    for boundary in range(7, 0, -1):
        for hold in PIECES:
            if (route := match(0, hold, PIECES, boundary)) is not None:
                return hold, route, 7 - boundary
    return None


def find(budget, setup_locks, fresh=True, opening=None):
    by_cell = defaultdict(list)
    options = defaultdict(list)
    for tile in tiles(4):
        if tile.piece != "T":
            for i in range(40):
                if (tile.occupancy >> i) & 1:
                    by_cell[i].append(tile)
    for tile in tiles(2):
        options[tile.piece].append(tile)
    nodes = 0
    counts = Counter()

    def prefixes(used, need, allowed, stage):
        nonlocal nodes
        nodes += 1
        if nodes > budget:
            return
        if len(stage) == setup_locks:
            if not need:
                yield used, stage
            return
        if need:
            low = (need & -need).bit_length() - 1
            candidates = by_cell[low]
        else:
            occupied = (~used & allowed) >> 20
            candidates = (
                tile
                for i in range(20)
                if occupied & (1 << i)
                for tile in by_cell[20 + i]
            )
        for tile in candidates:
            if tile.occupancy & (used | ~allowed):
                continue
            if sum(prior.piece == tile.piece for prior in stage) >= (1 if fresh else 2):
                continue
            yield from prefixes(
                used | tile.occupancy, need & ~tile.occupancy, allowed, (*stage, tile)
            )

    for center in (2, 7, 1, 8, 3, 6, 4, 5):
        spin_footprint = (1 << center) | (7 << (10 + center - 1))
        for mask, placements in prefixes(
            0, FLOOR_ROWS ^ spin_footprint, REGION_ROWS ^ spin_footprint, ()
        ):
            counts["covers"] += 1
            keys = t_spin_keys(mask, center)
            if not keys:
                continue
            counts["reachable_t"] += 1
            missing = (
                next(
                    (
                        piece
                        for piece in PIECES
                        if piece != "T" and all(p.piece != piece for p in placements)
                    ),
                    "",
                )
                if fresh
                else ""
            )
            suffixes = pc_suffixes(mask >> 20, missing, options, repeats=not fresh)
            if not suffixes:
                if pc_suffixes(
                    mask >> 20, missing, options, direct=False, repeats=not fresh
                ):
                    counts["static_tiling_only"] += 1
                continue
            counts["reachable_pc"] += 1
            orders = list(build_orders(placements))
            if not orders:
                continue
            counts["reachable_setup_and_pc"] += 1
            supplies = [
                (order, suffix, phases)
                for order in orders
                for suffix in suffixes
                if (
                    phases := list(
                        possible_phases(
                            "".join(tile.piece for tile in order) + "T" + suffix
                        )
                    )
                )
                and (not fresh or 0 in phases)
            ]
            hold_start = None
            hold_path = None
            if not supplies or opening is not None:
                if fresh:
                    continue
                for route in orders:
                    prefix = "".join(tile.piece for tile in route) + "T"
                    for draw_suffix in suffixes:
                        if (
                            compat := with_hold(prefix + draw_suffix, opening)
                        ) is not None:
                            hold_start, hold_path, phase = compat
                            break
                    if hold_path is not None:
                        break
                if hold_path is None:
                    continue
                phases = [phase]
            else:
                route, draw_suffix, phases = supplies[0]
                prefix = "".join(tile.piece for tile in route) + "T"
            moves = [
                {
                    "piece": tile.piece,
                    "move": tile.descriptor,
                    "keys": direct_keys(tile),
                }
                for tile in route
            ]
            moves.append(
                {"piece": "T", "move": [0, 2, center - 1, 37, 2], "keys": keys}
            )
            moves.extend(
                {
                    "piece": tile.piece,
                    "move": tile.descriptor,
                    "keys": direct_keys(tile),
                }
                for tile in suffixes[draw_suffix]
            )
            raw_draws = prefix + draw_suffix
            if hold_path is not None:
                raw_draws = "".join(piece for piece, _ in hold_path)
                for move, (_, use_hold) in zip(moves, hold_path, strict=True):
                    if use_hold:
                        move["move"][0] = 1
                        move["keys"].insert(1, 1)
            return {
                "prefix_states": nodes,
                "search_counts": counts,
                "raw_draws": raw_draws,
                "initial_hold": hold_start,
                "played_pieces": prefix + draw_suffix,
                "possible_bag_phases": phases,
                "first_bag_orders": len(orders),
                "second_bag_prefixes": len(suffixes),
                "success_probability_for_this_fixed_no_hold_geometry": (
                    len(supplies) / (5040 * 210) if fresh else None
                ),
                "moves": moves,
            }
    return {
        "prefix_states": nodes,
        "search_counts": counts,
        "move_witness_found": False,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                f"{i},{fresh}": find(40_000, i, fresh)
                for i in (5, 6)
                for fresh in (True, False)
            },
            indent=2,
        )
    )
