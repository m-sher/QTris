"""Compile and query exhaustive physical five-lock perfect clears from empty."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

from tsd_pc2 import FULL_ROW as ROW, PIECES, cells, tiles


NAMES = "?" + PIECES
T = NAMES.index("T")
FORMAT = "qtris-empty-pc5-v1"


def rows(board):
    return [0] * 38 + [board >> 10, board & ROW]


def possible_spin(before, tile):
    shape = cells(tile.piece, tile.rotation)
    left = tile.col - min(x for _, x in shape)
    anchor = tile.anchor

    def blocked(y, x):
        return not (0 <= x < 10 and 0 <= y < 40) or bool(
            before & (1 << ((39 - y) * 10 + x))
        )

    if tile.piece == "T":
        return (
            sum(
                blocked(anchor + dy, left + dx)
                for dy, dx in ((0, 0), (0, 2), (2, 0), (2, 2))
            )
            >= 3
        )
    return all(
        any(blocked(anchor + y + dy, left + x + dx) for y, x in shape)
        for dy, dx in ((-1, 0), (0, -1), (0, 1))
    )


def geometry():
    layers = [{} for _ in range(5)]
    footprint = tuple(tiles(2))
    successors = {0}
    for depth in range(4, -1, -1):
        graph = defaultdict(lambda: defaultdict(set))
        for after in sorted(successors):
            low, high = after & ROW, after >> 10
            expanded = [(after, 0)]
            if not high:
                expanded.extend(((ROW | low << 10, 1), (low | ROW << 10, 1)))
            if not after:
                expanded.append((ROW | ROW << 10, 2))
            for filled, cleared in expanded:
                for tile in footprint:
                    mask = tile.occupancy
                    if filled & mask != mask:
                        continue
                    before = filled ^ mask
                    if not before and depth or before and not depth:
                        continue
                    old_low, old_high = before & ROW, before >> 10
                    if old_low == ROW or old_high == ROW or old_high and not old_low:
                        continue
                    if not (mask & ROW or before & (mask >> 10)):
                        continue
                    if cleared and after and not possible_spin(before, tile):
                        continue
                    graph[before][NAMES.index(tile.piece)].add(after)
        layers[depth] = graph
        successors = set(graph)
    return layers


def two_row_stocks():
    full = ROW | ROW << 10
    by_cell = [[] for _ in range(20)]
    for tile in tiles(2):
        for cell in range(20):
            if tile.occupancy & (1 << cell):
                by_cell[cell].append((tile.piece, tile.occupancy))

    @cache
    def fill(board):
        if board == full:
            return {""}
        space = full ^ board
        first = (space & -space).bit_length() - 1
        return {
            "".join(sorted(piece + tail))
            for piece, mask in by_cell[first]
            if not board & mask
            for tail in fill(board | mask)
        }

    return sorted(fill(0))


@dataclass(frozen=True)
class Edge:
    after: int
    piece: int
    lines: int
    spin: int
    keys: tuple


def exact_layers(geom):
    from TetrisEnv.CSurvivalRollout import CSurvivalRollout

    engine = CSurvivalRollout(max_holes=None)
    layers, work = [], []
    states = {0}
    for graph in geom:
        requests = [
            (board, piece, allowed)
            for board in sorted(states)
            for piece, allowed in sorted(graph[board].items())
        ]
        layer = {}
        following = set()
        enumerated = 0
        for i in range(0, len(requests), 256):
            cohort = requests[i : i + 256]
            batch = engine.enumerate(
                [rows(board) for board, _, _ in cohort],
                [[piece, piece, 1, 2, 3, 4, 5] for _, piece, _ in cohort],
                [4] * len(cohort),
                [-1] * len(cohort),
            )
            enumerated += len(batch.moves)
            low = ~batch.boards[:, :-2].any(axis=1)
            for index, (before, piece, allowed) in enumerate(cohort):
                first, last = batch.offsets[index : index + 2]
                options = {}
                for place in range(first, last):
                    if not low[place]:
                        continue
                    board = batch.boards[place]
                    after = (int(board[-2]) << 10) | int(board[-1])
                    bank, _, lines, _, died = map(int, batch.effects[place])
                    if after not in allowed or bank < 4 or died:
                        continue
                    spin = int(batch.moves[place, 4])
                    keys = tuple(int(k) for k in batch.keys[place] if k != 11)
                    result = Edge(after, piece, lines, spin, keys)
                    signature = after, lines, spin
                    previous = options.get(signature)
                    if previous is None or (len(keys), keys) < (
                        len(previous.keys),
                        previous.keys,
                    ):
                        options[signature] = result
                if options:
                    layer.setdefault(before, []).extend(options.values())
                    following.update(edge.after for edge in options.values())
        layers.append(layer)
        work.append(
            dict(requests=len(requests), enumerated=enumerated, boards=len(layer))
        )
        states = following
    complete = {0}
    for i in reversed(range(5)):
        remaining = {
            before: [edge for edge in edges if edge.after in complete]
            for before, edges in layers[i].items()
        }
        layers[i] = {before: edges for before, edges in remaining.items() if edges}
        complete = set(layers[i])
    return layers, work


def route_category(edges):
    primary = next((e for e in edges[:-1] if e.lines), None)
    if primary is None:
        return "PC2"
    return "T1+PC1" if primary.spin == 2 else "mini1+PC1"


def witness_order(edges):
    return sum(len(edge.keys) for edge in edges), tuple(edge.keys for edge in edges)


def compile_recipes(layers):
    catalog = defaultdict(dict)
    shapes = Counter()

    def traverse(depth, board, path):
        if depth < 5:
            for edge in layers[depth].get(board, ()):
                traverse(depth + 1, edge.after, (*path, edge))
            return
        category = route_category(path)
        if board or sum(e.lines for e in path) != 2:
            raise ValueError("Accepted geometry does not return empty in two rows")
        shapes[category] += 1
        pieces = "".join(NAMES[edge.piece] for edge in path)
        holdable = sum(1 << i for i, edge in enumerate(path) if len(edge.keys) < 15)
        clear_at = next((i + 1 for i, edge in enumerate(path[:-1]) if edge.lines), 0)
        key = category, holdable, clear_at
        earlier = catalog[pieces].get(key)
        if earlier is None or witness_order(path) < witness_order(earlier):
            catalog[pieces][key] = path

    traverse(0, 0, ())
    packed = [
        [
            pieces,
            [
                dict(
                    category=category,
                    holdable=holdable,
                    clear_at=clear_at,
                    edges=[vars(edge) for edge in path],
                )
                for (category, holdable, clear_at), path in sorted(recipes.items())
            ],
        ]
        for pieces, recipes in sorted(catalog.items())
    ]
    return packed, dict(shapes)


@dataclass(frozen=True)
class Route:
    moves: tuple
    edges: tuple
    category: str
    ending_hold: int
    consumed: int
    generated: int
    bank: int
    combo: int
    credit: int


class Book:
    def __init__(self, payload):
        if payload["format"] != FORMAT:
            raise ValueError("Expected an exact empty-board PC5 book")
        self.patterns = {}
        self.children = defaultdict(set)
        for pieces, records in payload["recipes"]:
            word = bytearray(NAMES.index(p) for p in pieces)
            word = bytes(word)
            for i, p in enumerate(word):
                self.children[word[:i]].add(p)
            self.patterns[word] = [
                (
                    rec["category"],
                    rec["holdable"],
                    rec["clear_at"],
                    tuple(
                        Edge(
                            e["after"],
                            e["piece"],
                            e["lines"],
                            e["spin"],
                            tuple(e["keys"]),
                        )
                        for e in rec["edges"]
                    ),
                )
                for rec in records
            ]

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def supplies(self, raw, held):
        def descend(word, cursor, hold, swaps):
            if len(word) == 5:
                for category, holdable, clear_at, edges in self.patterns[word]:
                    if holdable & swaps == swaps:
                        yield category, clear_at, edges, swaps, cursor, hold
                return
            next_types = self.children[word]
            active = raw[cursor]
            if active in next_types:
                yield from descend(word + bytes((active,)), cursor + 1, hold, swaps)
            usable = hold or raw[cursor + 1]
            if usable in next_types and hold != active:
                yield from descend(
                    word + bytes((usable,)),
                    cursor + 1 + int(not hold),
                    active,
                    swaps | (1 << len(word)),
                )

        if len(raw) != 6 or not 0 <= held <= 7 or any(p < 1 or p > 7 for p in raw):
            raise ValueError("Expected six visible raw pieces and a legal hold")
        yield from descend(b"", 0, held, 0)

    def choices(self, raw, held, bank):
        """Return the best exact path to each distinct actual draw and held exit."""
        best = {}
        for category, clear_at, edges, swaps, cursor, hold in self.supplies(raw, held):
            ending_bank, gross = bank, 0
            for edge in edges:
                if edge.lines:
                    base = 5 if not edge.after else (2 if edge.spin == 2 else 0)
                    gross += base + int(ending_bank >= 0)
                    ending_bank += 1
            growth = max(0, ending_bank if ending_bank >= 4 else 0)
            growth -= bank if bank >= 4 else 0
            keys = tuple(
                ((1,) if swaps & (1 << i) else ()) + edge.keys
                for i, edge in enumerate(edges)
            )
            route = Route(
                keys,
                edges,
                category,
                hold,
                cursor,
                gross,
                ending_bank,
                int(clear_at == 4),
                gross + growth,
            )
            marker = cursor, hold
            current = best.get(marker)
            if current is None or preference(route) < preference(current):
                best[marker] = route
        return tuple(sorted(best.values(), key=preference))


def preference(route):
    return -route.credit, -route.generated, sum(map(len, route.moves)), route.moves


def words(phase, length):
    first = min(7 - phase, length)
    for prefix in permutations(range(1, 8), first):
        for suffix in permutations(range(1, 8), length - first):
            yield prefix + suffix


def survey(book):
    totals = []
    category_order = {"PC2": 7, "mini1+PC1": 9, "T1+PC1": 11}
    for phase in range(7):
        for hold in range(8):
            supply, any_category, best_category, exit_counts = (
                0,
                Counter(),
                Counter(),
                Counter(),
            )
            for raw in words(phase, 5 if hold else 6):
                visible = raw if not hold else (*raw, 1)
                categories, exits = set(), set()
                for category, _, _, _, cursor, held in book.supplies(visible, hold):
                    categories.add(category)
                    exits.add((cursor, held))
                supply += 1
                any_category.update(categories)
                exit_counts[len(exits)] += 1
                best_category[
                    max(categories, key=category_order.get) if categories else "none"
                ] += 1
            totals.append(
                dict(
                    phase=phase,
                    hold=NAMES[hold],
                    contexts=supply,
                    any_category=dict(any_category),
                    best_category=dict(best_category),
                    exits=dict(exit_counts),
                )
            )
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("geometry", "compile", "survey"))
    p.add_argument("path", type=Path, nargs="?")
    args = p.parse_args()
    start = perf_counter()
    if args.mode == "survey":
        if args.path is None:
            p.error("Supply the exact compiled book path")
        print(json.dumps(dict(phases=survey(Book.load(args.path)))))
        return
    geom = geometry()
    counts = [
        dict(
            boards=len(g),
            roots=sum(len(m) for m in g.values()),
            edges=sum(len(after) for m in g.values() for after in m.values()),
        )
        for g in geom
    ]
    if args.mode == "geometry":
        print(
            json.dumps(
                dict(
                    geometry=counts,
                    exact_cover_stocks=two_row_stocks(),
                    seconds=perf_counter() - start,
                )
            )
        )
        return
    if args.path is None or args.path.exists():
        p.error("Choose a fresh exact book output path")
    layers, work = exact_layers(geom)
    recipes, paths = compile_recipes(layers)
    stocks = two_row_stocks()
    assert {"".join(sorted(pieces)) for pieces, _ in recipes} == set(stocks)
    data = dict(
        format=FORMAT,
        recipes=recipes,
        paths=paths,
        geometry=counts,
        exact_cover_stocks=stocks,
        native_work=work,
        seconds=perf_counter() - start,
    )
    with args.path.open("x") as out:
        json.dump(data, out, separators=(",", ":"))
    print({k: v for k, v in data.items() if k != "recipes"}, "typed", len(recipes))


if __name__ == "__main__":
    main()
