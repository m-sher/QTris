"""Measure whether a certified PC5 can improve the next public PC10 entry."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from itertools import combinations, product
from math import perm
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from chain_audit import payable, score, shapes_and_kicks
from empty_pc5 import Book, NAMES, Route, preference, rows
from empty_pc5_check import chaining_bound, recipe_audit
from known_book_keycheck import core
from pc10_early_pc5 import output, read, replay
from retro_bellman import PIECE_UNITS, reveal_sequences
from retro_book import ALL, revealed
from retro_boundary_hold_value import exact, raw_tail, step_book
from retro_cold import NativePublic
from retro_retile_closure import digest, load
from retro_warm import PackedBook, load_library
from tsd_pc2 import tiles


PANELS = ("dev08", "rep08", "long512_08")
SYNTHETIC_SEED = 161875
SYNTHETIC_PER_PHASE = 48
PHASE_TAILS = 24
ROOT_LEDGER = (
    "keys",
    "total_future_suffixes",
    "target_suffixes",
    "completed_suffixes",
    "attempted_credit",
    "attempted_locks",
    "successful_credit",
)


def phase(mask):
    return (1 - mask.bit_count()) % 7


def input_counts():
    def raw_count(start, length):
        offset = 7 - start
        count = 1
        while length:
            size = min(offset, length)
            count *= perm(7, size)
            length -= size
            offset = 7
        return count

    return [
        dict(
            phase=p,
            public_six_with_hold=7 * raw_count(p, 6),
            ordered_ten_with_hold=7 * raw_count(p, 10),
        )
        for p in range(7)
    ]


def four_row_covers():
    """Count static placements labeled by piece, with reflection kept distinct."""
    full = (1 << 40) - 1
    by_cell = [[] for _ in range(40)]
    for tile in tiles(4):
        cells = [4 * (i % 10) + i // 10 for i in range(40) if tile.occupancy >> i & 1]
        mask = sum(1 << i for i in cells)
        piece = PIECE_UNITS[NAMES.index(tile.piece)]
        for i in cells:
            by_cell[i].append((mask, piece))

    @cache
    def count(board):
        if board == full:
            return {0: 1}
        free = full ^ board
        first = (free & -free).bit_length() - 1
        result = Counter()
        for tile, piece in by_cell[first]:
            if not board & tile:
                for stock, number in count(board | tile).items():
                    result[stock + piece] += number
        return result

    result = count(0)
    return result, count.cache_info().currsize


def warm_inventory(physical, static):
    supply = PIECE_UNITS[1:]
    profiles = {
        length: tuple(map(sum, combinations(supply, length))) for length in range(1, 8)
    }
    output = []
    for p in range(7):
        segments = [7 - p]
        left = 10 - segments[0]
        if left > 7:
            segments.append(7)
            left -= 7
        segments.append(left)
        bags = set(map(sum, product(*(profiles[n] for n in segments))))
        available = {stock + carry for stock in bags for carry in supply}
        placements = set()
        totals = Counter()
        for stock in available:
            possible = [stock - piece for piece in supply if stock & (31 * piece)]
            placements.update(possible)
            totals["static_supported"] += any(a in static for a in possible)
            totals["atlas_supported"] += any(a in physical for a in possible)
        output.append(
            dict(
                phase=p,
                distinct_eleven_inventories=len(available),
                distinct_ten_placements=len(placements),
                **totals,
                static_placement_classes=len(placements & static.keys()),
                atlas_placement_classes=len(placements & physical),
                static_tilings=sum(static[a] for a in placements if a in static),
            )
        )
    return output


def route_choices(book, visible, held, bank, combo):
    choices = {}
    for category, _, edges, swaps, consumed, hold in book.supplies(visible, held):
        end_bank, end_combo, gross = bank, combo, 0
        for edge in edges:
            (end_bank, end_combo, attack), _, difficult = score(
                edge.lines, edge.spin, not edge.after, end_bank, end_combo
            )
            if edge.lines and not difficult:
                raise ValueError("A recipe would break the bank")
            gross += attack
        keys = tuple(
            ((1,) if swaps >> i & 1 else ()) + edge.keys for i, edge in enumerate(edges)
        )
        if consumed != 5:
            raise ValueError("An occupied hold consumed more than five pieces")
        route = Route(
            keys,
            edges,
            category,
            hold,
            consumed,
            gross,
            end_bank,
            end_combo,
            gross + payable(end_bank) - payable(bank),
        )
        if keys in choices and choices[keys] != route:
            raise ValueError("One key path has inconsistent effects")
        choices[keys] = route
    return tuple(sorted(choices.values(), key=preference))


def double_short(book, public, first):
    visible, mask, _, _, _ = public
    tapes = reveal_sequences(mask, 4)
    exit_states = {(p.ending_hold, p.bank, p.combo) for p in first}
    hits = sum(
        any(
            next(book.supplies((visible[5], *tail, 1), held), None) is not None
            for held, _, _ in exit_states
        )
        for tail, _ in tapes
    )
    if hits:
        raise ValueError("A second PC5 would contradict the complete inventory bound")
    return dict(
        worlds=len(tapes),
        feasible=hits,
        paths=len(first),
        holds=sorted({held for held, _, _ in exit_states}),
        end_states=len(exit_states),
        first_credit=first[0].credit,
    )


def short_steps(first, bank, combo):
    steps = []
    for keys, edge in zip(first.moves, first.edges, strict=True):
        (bank, combo, attack), _, _ = score(
            edge.lines, edge.spin, not edge.after, bank, combo
        )
        steps.append(
            dict(
                keys=keys,
                board=rows(edge.after),
                effect=[bank, combo, edge.lines, attack, 0],
            )
        )
    return steps


def follow_long(planner, public, raw, cursor, target, cache):
    _, mask, hold, bank, combo = public
    node = planner.book.roots[0]
    moves = []
    initial_forecast = None
    for i in range(cursor, cursor + 10):
        visible = raw[i : i + 6]
        position = visible, mask, hold, bank, combo
        key = node, position, target
        if key not in cache:
            cache[key] = exact(planner, node, position, target)
        action, forecast = cache[key]
        if i == cursor:
            initial_forecast = forecast
        if not (
            forecast["target_suffixes"]
            if i == cursor
            else forecast["completed_suffixes"]
        ):
            break
        move = step_book(action, bank, combo)
        moves.append(move)
        new_bank, combo, _, attack, _ = move["effect"]
        target = max(0, target - attack - payable(new_bank) + payable(bank))
        bank, hold = new_bank, move["hold"]
        mask = revealed(mask, raw[i + 6 : i + 7])
        node = action.states[0]
    if len(moves) == 10 and any(moves[-1]["board"]):
        raise ValueError("The ten-lock route failed to return empty")
    return moves, (mask, hold, bank, combo), initial_forecast


def phase_pair(root, first, book, planner, environment, rules):
    visible, mask, hold, bank, combo = root["public"]
    original = tuple(visible), mask, hold, bank, combo
    second_mask_phase = (phase(mask) + 5) % 7
    short_steps_first = short_steps(first, bank, combo)
    histories, cache = [], {}

    def endpoint(trail):
        generated = sum(step["effect"][3] for step in trail)
        net_bank = payable(trail[-1]["effect"][0]) - payable(bank) if trail else 0
        end_cells = sum(row.bit_count() for row in trail[-1]["board"]) if trail else 0
        return dict(
            locks=len(trail),
            generated=generated,
            net_bank=net_bank,
            credit=generated + net_bank,
            stock_adjusted=generated + net_bank + 0.3 * end_cells,
            returns=sum(not any(step["board"]) for step in trail),
        )

    for trial in range(PHASE_TAILS):
        raw = raw_tail(root, trial, 22, "pc5-pc10-phase-v1")
        shifted_mask = revealed(mask, raw[6:11])
        if phase(shifted_mask) != second_mask_phase:
            raise ValueError("The PC5 shifted by the wrong public bag phase")
        shifted = raw[5:11], shifted_mask, first.ending_hold, first.bank, first.combo
        _, same_target = exact(planner, planner.book.roots[0], shifted, 12)
        following, _, after_short = follow_long(
            planner, shifted, raw, 5, 18 - first.credit, cache
        )
        ten, (_, ten_hold, ten_bank, ten_combo), initial = follow_long(
            planner, original, raw, 0, 12, cache
        )
        last = (
            route_choices(book, raw[10:16], ten_hold, ten_bank, ten_combo)
            if len(ten) == 10
            else ()
        )
        if last:
            ten += short_steps(last[0], ten_bank, ten_combo)
        pc5_then_pc10 = short_steps_first + following
        audits = sum(
            replay(environment, root["seed"], original, raw, path, rows(0), rules)
            for path in (pc5_then_pc10, ten)
        )
        histories.append(
            dict(
                raw=raw,
                after_short_target=after_short["target_probability"],
                after_short_target_12=same_target["target_probability"],
                after_short_surplus_12=same_target["expected_prefix_advantage"],
                after_short_any=after_short["completion_probability"],
                after_short_expected_surplus=after_short["expected_prefix_advantage"],
                incumbent_pc10_target=initial["target_probability"],
                incumbent_pc10_any=initial["completion_probability"],
                short_first=endpoint(pc5_then_pc10),
                long_first=endpoint(ten),
                short_keys=[s["keys"] for s in pc5_then_pc10],
                long_keys=[s["keys"] for s in ten],
                verified_locks=audits,
            )
        )
    return histories


def synthetic(book):
    random = Random(SYNTHETIC_SEED)
    all_rows = []
    for p in range(7):
        count = 0
        contexts = set()
        while len(contexts) < SYNTHETIC_PER_PHASE:
            raw = tuple(random.sample(range(1, 8), 7) + random.sample(range(1, 8), 7))
            visible = raw[p : p + 6]
            bag_start = 7 * ((p + 5) // 7)
            mask = revealed(ALL, raw[bag_start : p + 6])
            if phase(mask) != p:
                raise ValueError(
                    "The reconstructed phase disagrees with the known tape"
                )
            held = random.randint(1, 7)
            first = route_choices(book, visible, held, 4, 0)
            count += 1
            public = visible, mask, held, 4, 0
            if not first or public in contexts:
                continue
            contexts.add(public)
            detail = double_short(book, public, first)
            all_rows.append(dict(public=public, phase=p, short=detail))
        print(
            f"phase {p}: {len(contexts)} distinct certified roots from {count} draws",
            flush=True,
        )
    return all_rows


def aggregate(cohort):
    supported = [r for r in cohort if r["short"]]
    result = dict(roots=len(cohort), with_pc5=len(supported))
    result.update(
        distinct_exit_roots=sum(r["short"]["end_states"] > 1 for r in supported),
        double_short_worlds=sum(r["short"]["worlds"] for r in supported),
        double_short_completions=sum(r["short"]["feasible"] for r in supported),
    )
    baseline = [r["pc10"] for r in cohort if "pc10" in r]
    if baseline:
        result.update(
            pc10_target=mean(x["target_probability"] for x in baseline),
            pc10_any=mean(x["completion_probability"] for x in baseline),
            pc10_surplus=mean(x["expected_prefix_advantage"] for x in baseline),
            supported_pc10_target=mean(
                r["pc10"]["target_probability"] for r in supported
            )
            if supported
            else None,
        )
    return result


def summarize_pairs(natural):
    def sample(rows):
        trials = [t for row in rows for t in row["phase_pairs"]]
        summary = dict(
            roots=len(rows),
            trials=len(trials),
            verified_locks=sum(t["verified_locks"] for t in trials),
        )
        if trials:
            for arm in ("short_first", "long_first"):
                summary[arm] = dict(
                    both=sum(t[arm]["returns"] == 2 for t in trials),
                    both_and_18=sum(
                        t[arm]["returns"] == 2 and t[arm]["credit"] >= 18
                        for t in trials
                    ),
                    completed_prefix=sum(t[arm]["locks"] == 15 for t in trials),
                    partial_credit_mean=mean(t[arm]["credit"] for t in trials),
                    partial_stock_adjusted_mean=mean(
                        t[arm]["stock_adjusted"] for t in trials
                    ),
                )
            summary.update(
                mean_next_pc10_target=mean(t["after_short_target"] for t in trials),
                mean_next_pc10_target_12=mean(
                    t["after_short_target_12"] for t in trials
                ),
                mean_next_pc10_surplus_12=mean(
                    t["after_short_surplus_12"] for t in trials
                ),
                mean_next_pc10_surplus=mean(
                    t["after_short_expected_surplus"] for t in trials
                ),
                mean_root_pc10_target=mean(t["incumbent_pc10_target"] for t in trials),
            )
        return summary

    groups = {
        p: [row for row in rows if "phase_pairs" in row] for p, rows in natural.items()
    }
    return {
        **{p: sample(rows) for p, rows in groups.items()},
        "all": sample([r for rows in groups.values() for r in rows]),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for field in (
        "census",
        "short_book",
        "book",
        "closure",
        "overlay",
        "library",
        "output",
    ):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path.")
    hashes = {k: digest(v) for k, v in vars(args).items() if k != "output"}
    census = read(args.census)
    if any(
        census["hashes"][k] != hashes[k]
        for k in ("book", "closure", "overlay", "library")
    ):
        raise ValueError("Exact PC10 inputs differ from the verified source census")
    short_book = Book.load(args.short_book)
    recipe_check = recipe_audit(short_book)
    environment, rules = core(), shapes_and_kicks()
    covers, memo_states = four_row_covers()
    bounds = dict(
        input_counts=input_counts(),
        static_covers=dict(
            tilings=sum(covers.values()),
            memo_states=memo_states,
            inventory_classes=len(covers),
        ),
        prior_double_pc5_bound=chaining_bound(),
    )
    print(bounds, flush=True)
    graph = load(args.book, args.closure, args.overlay)
    packed = PackedBook(graph)
    root_node = graph.roots[0]
    ranges, profiles = packed.arrays[4:]
    bounds["warm_inventory"] = warm_inventory(
        set(map(int, profiles[ranges[root_node] : ranges[root_node + 1]])), covers
    )
    print("warm inventory", bounds["warm_inventory"], flush=True)
    natural = {}
    with NativePublic(load_library(args.library), packed) as planner:
        for panel in PANELS:
            evaluated = []
            for row in census["panels"][panel]:
                public = row["public"]
                visible, mask, hold, bank, combo = public
                if bank < 4 or not hold or row["available_locks"] < 10:
                    continue
                began = perf_counter()
                first = route_choices(short_book, visible, hold, bank, combo)
                results = double_short(short_book, public, first) if first else None
                elapsed_ms = 1000 * (perf_counter() - began)
                if bool(first) != ("exact" in row):
                    raise ValueError(
                        "Exhaustive native and recipe PC5 presence disagree"
                    )
                _, evaluation = exact(planner, graph.roots[0], public, 12)
                _, canonical = exact(
                    planner, graph.roots[0], (visible, mask, hold, 4, -1), 12
                )
                if any(evaluation[k] != canonical[k] for k in ROOT_LEDGER):
                    raise ValueError(
                        "Score normalization changed an empty warm root decision"
                    )
                entry = dict(
                    seed=row["seed"],
                    lock=row["lock"],
                    public=public,
                    phase=phase(mask),
                    short=results,
                    pc10=evaluation,
                    short_ms=elapsed_ms,
                )
                if first:
                    entry["phase_pairs"] = phase_pair(
                        row, first[0], short_book, planner, environment, rules
                    )
                    print("paired", row["seed"], row["lock"], flush=True)
                evaluated.append(entry)
            natural[panel] = evaluated
            print(panel, aggregate(evaluated), flush=True)
    generated = synthetic(short_book)
    output(
        args.output,
        dict(
            hashes=hashes,
            source_hashes=census["hashes"],
            bounds=bounds,
            independently_verified_recipes=recipe_check,
            natural=natural,
            synthetic=generated,
            paired_phase_tails=PHASE_TAILS,
            paired_phase=summarize_pairs(natural),
            canonical_root_ledgers_checked=sum(map(len, natural.values())),
            natural_by_panel={
                panel: aggregate(group) for panel, group in natural.items()
            },
            natural_by_phase={
                p: aggregate(
                    [r for group in natural.values() for r in group if r["phase"] == p]
                )
                for p in range(7)
            },
            synthetic_by_phase={
                p: aggregate([r for r in generated if r["phase"] == p])
                for p in range(7)
            },
        ),
    )


if __name__ == "__main__":
    main()
