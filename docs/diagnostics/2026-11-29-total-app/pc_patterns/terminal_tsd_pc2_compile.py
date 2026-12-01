"""Compile native no-clear prefixes for the geometry-only TSD-to-PC2 atlas."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
from gzip import compress
from hashlib import sha256
import json
from pathlib import Path
import sys

from chain_audit import score, shapes_and_kicks
from public_pressure_verify import move_board
from single_t_triple_inventory import bag_inventory
from terminal_tsd_pc2 import rows
from terminal_tsd_pc2_atlas import (
    BUILDS,
    CATALOG_SHA,
    HORIZON,
    T,
    Family,
    contains,
    unit,
)

FORMAT = "qtris-terminal-tsd-pc2-prefix-v1"


def attainable_inventory():
    """Grant an arbitrary entering reserve in every lawful seven-bag phase."""
    draws = {
        supply for mask in range(128) for supply, _ in bag_inventory(mask, HORIZON)
    }
    return {
        consumed - unit(terminal)
        for supply in draws
        for initial in range(1, 8)
        if (consumed := supply + unit(initial))
        for terminal in range(1, 8)
        if contains(consumed, terminal)
    }


def atlas(family, rules):
    valid = attainable_inventory()
    layers = [defaultdict(dict) for _ in range(BUILDS)]
    kept = set()
    filtering = dict(
        eligible_classes=0,
        rejected_classes=0,
        physical_classes=0,
        eligible_covers=0,
        rejected_covers=0,
    )

    @cache
    def route(target, board, remaining):
        if not remaining:
            assert board == target
            return True
        depth = board.bit_count() // 4
        feasible = False
        for piece in range(1, 8):
            if not contains(remaining, piece):
                continue
            after_stock = remaining - unit(piece)
            for after, keys in family.build_moves(board, piece).items():
                if after & target != after or after_stock not in family.covers(
                    target ^ after
                ):
                    continue
                if route(target, after, after_stock):
                    layers[depth][board][piece, after] = keys
                    feasible = True
        return feasible

    for (last, inventory), links in family.inventories.items():
        possible = inventory + unit(T) + unit(last) in valid
        prefix = "eligible" if possible else "rejected"
        filtering[prefix + "_classes"] += len(links)
        for link in links:
            target = link["before"]
            filtering[prefix + "_covers"] += family.covers(target)[inventory]
            if possible and route(target, 0, inventory):
                kept.add(target)
                filtering["physical_classes"] += 1
    edges = []
    for layer in layers:
        level = {}
        for before, outgoing in layer.items():
            emitted = []
            for (piece, after), keys in sorted(outgoing.items()):
                actual, cleared, _, swapped = move_board(
                    rows(before), piece, piece, keys, rules
                )
                assert not cleared and not swapped and actual == rows(after)
                emitted.append((piece, after, keys))
            level[before] = emitted
        edges.append(level)
    finishes = {}
    for before in kept:
        links = []
        for native in family.finishes[before]:
            piece, next_mask = native["piece"], native["after_t"]
            t_keys, pc_keys = native["t_keys"], native["keys"]
            after_t, clear, spin, swap = move_board(rows(before), T, T, t_keys, rules)
            assert clear == 2 and spin == 2 and not swap and after_t == rows(next_mask)
            empty, clear, pc_spin, swap = move_board(
                after_t, piece, piece, pc_keys, rules
            )
            assert clear == 2 and not swap and not any(empty)
            (bank, combo, generated), _, _ = score(2, spin, False, 4, -1)
            (bank, _, last), _, _ = score(2, pc_spin, True, bank, combo)
            assert generated + last + bank - 4 == 13
            links.append((next_mask, t_keys, piece, pc_keys))
        finishes[before] = links
    filtering["geometry_states"] = route.cache_info().currsize
    filtering["emitted_states"] = [len(level) for level in edges]
    filtering["emitted_edges"] = [sum(map(len, level.values())) for level in edges]
    filtering["built_targets"] = len(kept)
    return edges, finishes, filtering


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    raw = args.catalog.read_bytes()
    assert sha256(raw).hexdigest() == CATALOG_SHA
    rules = shapes_and_kicks()
    edges, finishes, coverage = atlas(Family(json.loads(raw), rules), rules)
    root = Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv"
    library = next(root.glob("b2b_search*.so"), root / "b2b_search.so")
    data = dict(
        format=FORMAT,
        catalog_sha256=CATALOG_SHA,
        engine_sha256=sha256(library.read_bytes()).hexdigest(),
        build_locks=BUILDS,
        coverage=coverage,
        layers=edges,
        finishes=finishes,
    )
    assert "tensorflow" not in sys.modules
    with args.out.open("xb") as file:
        file.write(
            compress(
                json.dumps(data, separators=(",", ":"), sort_keys=True).encode(),
                mtime=0,
            )
        )
    print(coverage, flush=True)


if __name__ == "__main__":
    main()
