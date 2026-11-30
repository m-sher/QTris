"""Expand verified perfect-clear layouts by retiling around their scoring pieces."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random

from retro_book import COMPLETE, FORMAT, compile_layout, layout_from_example, score_lock
from retile import FULL, Layout, Tile
from chain_frontier import offline
from tsd_pc2 import PIECES, REGION_ROWS, cells


class TileSet(Layout):
    def __init__(self, shapes):
        if not shapes or len(shapes) % 5:
            raise ValueError("Expected a whole number of covered rows")
        self.height = len(shapes) * 4 // 10
        self.tiles = []
        self.by_kind = defaultdict(list)
        occupied = 0
        for kind, mask in shapes:
            if occupied & mask or mask.bit_count() != 4:
                raise ValueError("Expected disjoint tetrominoes")
            xy = tuple(
                (i % 10, i // 10) for i in range(10 * self.height) if mask & (1 << i)
            )
            self.by_kind[kind].append(len(self.tiles))
            self.tiles.append(Tile(kind, xy, mask))
            occupied |= mask
        if occupied != (1 << (10 * self.height)) - 1:
            raise ValueError("Expected an exact rectangular cover")
        self.all_tiles = (1 << len(shapes)) - 1
        self.boards = lru_cache(maxsize=2048)(self._board)
        self.options = lru_cache(maxsize=8192)(self._options)


def anchors_and_stages(layout, steps):
    filled = 0
    anchors = []
    stages = [(0, 1, 2, 3)]
    for tile, step in zip(layout.tiles, steps, strict=True):
        filled |= tile.occupied
        live = stages[-1]
        after = tuple(y for y in live if ((filled >> (10 * y)) & FULL) != FULL)
        if len(live) - len(after) != step["effects"][2]:
            raise ValueError("Anchor timing disagrees with original key trace")
        if after != live:
            anchors.append((tile.kind, tile.occupied))
            stages.append(after)
    return tuple(anchors), tuple(stages[:-1])


def pieces_for_stage(rows):
    for kind, name in enumerate(PIECES, 1):
        for rotation in range(4):
            coords = cells(name, rotation)
            left = min(x for _, x in coords)
            bottom = max(y for y, _ in coords)
            w = max(x for _, x in coords) - left + 1
            h = bottom - min(y for y, _ in coords) + 1
            for base in range(len(rows) - h + 1):
                for col in range(11 - w):
                    yield (
                        kind,
                        sum(
                            1 << (10 * rows[base + bottom - y] + col + x - left)
                            for y, x in coords
                        ),
                    )


def variants(anchors, stages, rng, limit, nodes, reset_supply=False):
    occupied = sum(mask for _, mask in anchors)
    pieces = set(
        option
        for stage in stages
        for option in pieces_for_stage(stage)
        if not option[1] & occupied
    )
    by_cell = [[] for _ in range(40)]
    for kind, mask in sorted(pieces):
        for i in range(40):
            if mask & (1 << i):
                by_cell[i].append((kind, mask))
    for options in by_cell:
        rng.shuffle(options)
    results = defaultdict(list)
    visits = 0

    max_copies = 2 if reset_supply else 3
    min_kinds = 6 if reset_supply else 5

    def fill(remaining, chosen, stock):
        nonlocal visits
        if visits >= nodes:
            return
        visits += 1
        if not remaining:
            if len(stock) >= min_kinds and max(stock.values()) <= max_copies:
                inventory = tuple(stock[i] for i in range(1, 8))
                results[inventory].append(tuple(sorted((*anchors, *chosen))))
            return
        cell = (remaining & -remaining).bit_length() - 1
        for kind, mask in by_cell[cell]:
            if mask & remaining == mask and stock[kind] < max_copies:
                stock[kind] += 1
                fill(remaining ^ mask, (*chosen, (kind, mask)), stock)
                stock[kind] -= 1
                if not stock[kind]:
                    del stock[kind]

    fill(REGION_ROWS ^ occupied, (), Counter(k for k, _ in anchors))
    group = list(results)
    rng.shuffle(group)
    for geometries in results.values():
        rng.shuffle(geometries)
    selected = []
    while group and len(selected) < limit:
        for k in group:
            selected.append(results[k].pop())
            if len(selected) == limit:
                break
        group = [k for k in group if results[k]]
    return selected, visits, len(results)


def maximum_warm_credit(graph):
    income = {(0, -1): 0}
    for mask in sorted(graph["edges"], key=int.bit_count):
        for combo in range(-1, 10):
            prior = income.get((mask, combo))
            if prior is None:
                continue
            for dest, _, hold, lines, base, _ in graph["edges"][mask]:
                if hold:
                    continue
                _, next_combo, attack = score_lock(4, combo, lines, base)
                key = (dest, next_combo)
                income[key] = max(income.get(key, 0), prior + attack + bool(lines))
    return max((v for (mask, _), v in income.items() if mask == COMPLETE), default=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--variants", type=int, default=8)
    p.add_argument("--nodes", type=int, default=100000)
    p.add_argument("--seed", type=int, default=72080)
    p.add_argument("--geometry-only", action="store_true")
    p.add_argument("--reset-supply", action="store_true")
    p.add_argument("--min-warm-credit", type=int, default=0)
    a = p.parse_args()
    if a.output.exists() or min(a.variants, a.nodes) < 1 or a.min_warm_credit < 0:
        p.error("Choose a fresh output and positive limits")
    if a.geometry_only and a.min_warm_credit:
        p.error("Scoring requires native compilation")
    rng = Random(a.seed)
    engine = None if a.geometry_only else offline().native_modules()[0]()
    records = [json.loads(s) for s in a.source.read_text().splitlines()]
    table, layouts, seen = set(), [], set()
    counts = Counter()
    for r in records[1:]:
        if not r["witness"]:
            continue
        for reflected in (False, True):
            original = layout_from_example(r, reflected)
            anchors, stages = anchors_and_stages(original, r["witness"]["steps"])
            signature = tuple(sorted((t.kind, t.occupied) for t in original.tiles))
            shapes = [signature]
            if (anchors, stages) not in table:
                table.add((anchors, stages))
                extra, visits, inventories = variants(
                    anchors, stages, rng, a.variants, a.nodes, a.reset_supply
                )
                counts["geometry_nodes"] += visits
                counts["summed_skeleton_inventories"] += inventories
                shapes.extend(extra)
            for variant in shapes:
                if variant in seen:
                    continue
                seen.add(variant)
                layout = TileSet(variant)
                if a.geometry_only:
                    graph = dict(tiles=variant)
                else:
                    graph = compile_layout(engine, layout)
                    if 0 not in graph["edges"]:
                        counts["no_executable_return"] += 1
                        continue
                    if a.min_warm_credit:
                        graph["optimistic_warm_credit"] = maximum_warm_credit(graph)
                        if graph["optimistic_warm_credit"] < a.min_warm_credit:
                            counts["below_warm_floor"] += 1
                            continue
                layouts.append(dict(seed=r["seed"], mirrored=reflected, **graph))
        print(r["seed"], len(layouts), flush=True)
    counts.update(
        skeletons=len(table), distinct_tilings=len(seen), layouts=len(layouts)
    )
    with a.output.open("x") as f:
        json.dump(
            dict(
                format="geometric-only" if a.geometry_only else FORMAT,
                source=str(a.source),
                reset_supply=a.reset_supply,
                min_warm_credit=a.min_warm_credit,
                discovery_seeds=[r["seed"] for r in records[1:]],
                counts=counts,
                layouts=layouts,
            ),
            f,
            separators=(",", ":"),
        )
    print(counts)


if __name__ == "__main__":
    main()
