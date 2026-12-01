"""Bound combo arming by exact 7-bag inventory with its outgoing hold and phase."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from combo_refill_motif import board_height
from combo_refill_play import ALL, current_mask, legal_word, natural_origins
from pc10_early_pc5 import output, read
from retro_retile_closure import digest
from retro_tile_order import covers
from single_t_triple_arming import MAX_MATURE_SETUP, PREVIEW, configure, stock


UNIT = tuple(0 if p == 0 else 1 << (4 * (p - 1)) for p in range(8))
WHOLE = sum(UNIT)
LEFT = sum(1 << (10 * y) for y in range(40))
RIGHT = LEFT << 9


def piece_types(mask):
    return [p for p in range(1, 8) if mask & (1 << (p - 1))]


@lru_cache(maxsize=256)
def bag_inventory(mask, n):
    """Enumerate consumed stocks and exact next-bag remainder without order."""
    mask = mask or ALL
    offered = piece_types(mask)
    if n < len(offered):
        return tuple(
            (sum(UNIT[p] for p in picked), mask ^ sum(1 << (p - 1) for p in picked))
            for picked in combinations(offered, n)
        )
    full_bags, tail = divmod(n - len(offered), 7)
    consumed = sum(UNIT[p] for p in offered) + full_bags * WHOLE
    return tuple(
        (consumed + partial, remaining)
        for partial, remaining in bag_inventory(ALL, tail)
    )


@lru_cache(maxsize=150_000)
def components_fit(gaps):
    pending = gaps
    while pending:
        piece = pending & -pending
        while True:
            expanded = (
                piece
                | ((piece & ~LEFT) >> 1)
                | ((piece & ~RIGHT) << 1)
                | (piece >> 10)
                | (piece << 10)
            ) & pending
            if expanded == piece:
                break
            piece = expanded
        if piece.bit_count() % 4:
            return False
        pending ^= piece
    return True


@lru_cache(maxsize=200_000)
def known_word(word, hold, shown, unknown_mask):
    if not word:
        return True
    if not shown:
        return legal_word(word, hold, unknown_mask)
    current = shown[0]
    return (
        word[0] == current
        and known_word(word[1:], hold, shown[1:], unknown_mask)
        or word[0] == hold
        and known_word(word[1:], current, shown[1:], unknown_mask)
    )


@lru_cache(maxsize=60_000)
def unheld_word(word, mask):
    if not word:
        return True
    mask = mask or ALL
    desired, *rest = word
    rest = tuple(rest)
    bit = 1 << (desired - 1)
    if mask & bit and unheld_word(rest, mask ^ bit):
        return True
    for held in piece_types(mask):
        after_hold = (mask ^ (1 << (held - 1))) or ALL
        if after_hold & bit and legal_word(rest, held, after_hold ^ bit):
            return True
    return False


def masks_from_root(raw, cursor, hold, steps):
    shown = raw[cursor : cursor + PREVIEW]
    known_played = shown[:steps]
    known_future = shown[steps:]
    mask = current_mask(raw[: cursor + PREVIEW])
    packed = stock(known_played, hold)
    if steps <= PREVIEW:
        return [(packed, mask, known_future)]
    return [
        (packed + tail, remaining, ())
        for tail, remaining in bag_inventory(mask, steps - PREVIEW)
    ]


def check_inventory(
    target, gaps, traits, choices, counts, empty_end=False, t_tiles=(), cover=covers
):
    options = []
    height = board_height(target)
    prior = [gaps ^ t for t in t_tiles if gaps & t == t and components_fit(gaps ^ t)]
    if t_tiles and not prior:
        return options
    for packed, mask, shown in choices:
        holds = (
            [0] if empty_end else [h for h in range(1, 8) if packed & (15 * UNIT[h])]
        )
        for hold in holds:
            counts["classes"] += 1
            word_fit = any(
                known_word(w, hold, shown, mask) if hold else unheld_word(w, mask)
                for w, _ in traits
            )
            if not word_fit:
                continue
            counts["word_classes"] += 1
            supply = packed - UNIT[hold]
            if t_tiles:
                feasible = supply & (15 * UNIT[6]) and any(
                    cover(g, supply - UNIT[6], height) for g in prior
                )
            else:
                feasible = cover(gaps, supply, height)
            if feasible:
                counts["cover_classes"] += 1
                options.append(
                    dict(stock=packed, hold=hold, remainder=mask, fixed=shown)
                )
    return options


def reset_inventory(catalog):
    counts, feasible = Counter(), []
    for target, traits in catalog:
        counts["targets"] += 1
        if not components_fit(target):
            continue
        counts["component_targets"] += 1
        n = target.bit_count() // 4
        for occupied in (False, True):
            choices = [(a, rem, ()) for a, rem in bag_inventory(ALL, n + occupied)]
            options = check_inventory(
                target, target, traits, choices, counts, not occupied
            )
            if options:
                counts["cover_targets_and_hold_modes"] += 1
                feasible.append(dict(target=target, options=options))
    return dict(counts=counts, feasible=feasible)


def mature_inventory(trace, catalog):
    tallies, feasible = Counter(), []
    for seed, (_, raw, states) in natural_origins(read(trace)).items():
        for root in states:
            tallies["roots"] += 1
            board = root["bits"]
            supply = {}
            for target, traits in catalog:
                material = target.bit_count() - root["stock"]
                if (
                    board & ~target
                    or material % 4
                    or not 0 <= material <= 4 * MAX_MATURE_SETUP
                ):
                    continue
                tallies["subset_pairs"] += 1
                gaps = target ^ board
                if not components_fit(gaps):
                    continue
                tallies["component_pairs"] += 1
                n = material // 4
                if n not in supply:
                    supply[n] = masks_from_root(raw, root["cursor"], root["hold"], n)
                options = check_inventory(target, gaps, traits, supply[n], tallies)
                if options:
                    tallies["cover_pairs"] += 1
                    feasible.append(dict(origin=root, target=target, options=options))
        print(trace.name, seed, tallies, flush=True)
    return dict(counts=tallies, feasible=feasible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motifs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traces", nargs="*", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output")
    catalog, _ = configure(args.motifs)
    reset = reset_inventory(catalog)
    print("reset inventory", reset["counts"], flush=True)
    output(
        args.out,
        dict(
            sources={p.name: digest(p) for p in (args.motifs, *args.traces)},
            max_mature_setup=MAX_MATURE_SETUP,
            reset=reset,
            mature={p.name: mature_inventory(p, catalog) for p in args.traces},
        ),
    )


if __name__ == "__main__":
    main()
