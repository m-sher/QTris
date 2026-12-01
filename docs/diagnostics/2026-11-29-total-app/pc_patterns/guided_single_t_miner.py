"""Mine single-T bursts with an inventory-compatible refill from a real exit."""

import argparse
from collections import Counter, defaultdict
from functools import cache, lru_cache
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import shapes_and_kicks
from combo_refill_motif import board_height, compact, endpoints, full, native_layer
from combo_refill_play import ALL, burst, fixture, load_rollout, replay
from known_book_keycheck import core
from pc10_early_pc5 import output, read
from pressure_preterminal_audit import fast_holes
from retro_retile_closure import digest
from retro_tile_order import covers, placements
from single_t_triple_inventory import UNIT, WHOLE, bag_inventory, components_fit


GOAL = ((1, 3, 1),) * 5 + ((3, 2, 14),)
DOUBLE = 2 * WHOLE
REFILL = 14
ANY_STOCK = REFILL * WHOLE
PIECES = range(1, 8)


def state(hold, mask):
    return (mask - 1) * 7 + hold - 1


def unpack(index):
    mask, hold = divmod(index, 7)
    return hold + 1, mask + 1


def indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def plays(wanted, hold, mask):
    for index in indices(mask):
        card = index + 1
        if card == wanted or hold == wanted:
            yield card, hold if card == wanted else card, (mask ^ (1 << index)) or ALL


@lru_cache(maxsize=300_000)
def end_states(word, hold, mask):
    if not word:
        return 1 << state(hold, mask)
    result = 0
    for _, reserve, remaining in plays(word[0], hold, mask):
        result |= end_states(word[1:], reserve, remaining)
    return result


@cache
def available(word):
    if max(Counter(word).values()) > 3:
        return 0, 0
    starts = finishes = 0
    for mask in range(1, ALL + 1):
        for hold in PIECES:
            end = end_states(word, hold, mask)
            if end:
                starts |= 1 << state(hold, mask)
                finishes |= end
    return starts, finishes


def arm_raw(word, hold, mask):
    raw = []
    for i, wanted in enumerate(word):
        card, hold, mask = next(
            (card, reserve, remaining)
            for card, reserve, remaining in plays(wanted, hold, mask)
            if end_states(word[i + 1 :], reserve, remaining)
        )
        raw.append(card)
    for _ in range(6):
        index = next(indices(mask))
        raw.append(index + 1)
        mask = (mask ^ (1 << index)) or ALL
    return tuple(raw)


def exits_from(rows):
    exits = defaultdict(int)
    for row in rows:
        end = compact(row["steps"][-1]["board"])
        if row["bits"].bit_count() != end.bit_count() + 4 * REFILL:
            raise ValueError("Unexpected motif stock change")
        exits[end] |= available(tuple(row["word"]))[1]
    return exits


def refill_classes(start_states, inventories):
    choices = defaultdict(int)
    for position in indices(start_states):
        hold, mask = unpack(position)
        for raw_stock, following in bag_inventory(mask, REFILL):
            available_stock = raw_stock + UNIT[hold]
            for reserve in PIECES:
                if not available_stock & (15 * UNIT[reserve]):
                    continue
                played = available_stock - UNIT[reserve]
                if played in inventories:
                    choices[played] |= 1 << state(reserve, following or ALL)
    return choices


def cover_tiles(gaps, inventory, height):
    path = []
    while gaps:
        first = (gaps & -gaps).bit_length() - 1
        tile, unit = next(
            (tile, unit)
            for tile, unit in placements(height)[first]
            if tile & gaps == tile
            and inventory & (15 * unit)
            and covers(gaps ^ tile, inventory - unit, height)
        )
        path.append((tile, (unit.bit_length() - 1) // 4 + 1))
        inventory -= unit
        gaps ^= tile
    assert not inventory and len(path) == REFILL
    return path


class ExitGuide:
    def __init__(self, exits, variance):
        inventories = {DOUBLE}
        if variance:
            inventories.update(
                DOUBLE + UNIT[a] - UNIT[b] for a in PIECES for b in PIECES
            )
        self.exits = exits
        self.variance = variance
        self.sources = defaultdict(list)
        self.counts = Counter()
        for board, states in sorted(exits.items()):
            stocks = refill_classes(states, inventories)
            if stocks:
                self.sources[board.bit_count() + 4 * REFILL].append((board, stocks))
        self.proposals = {}
        self.ranks = {}

    @lru_cache(maxsize=120_000)
    def matches(self, bits):
        self.counts["tested_boards"] += 1
        out = []
        height = board_height(bits)
        for exit_board, stocks in self.sources[bits.bit_count()]:
            if exit_board & ~bits:
                continue
            self.counts["subset_pairs"] += 1
            gaps = bits ^ exit_board
            if not components_fit(gaps):
                continue
            self.counts["component_pairs"] += 1
            if self.variance and not covers(gaps, ANY_STOCK, height):
                continue
            self.counts["typed_pairs"] += 1
            for inventory, ending_states in sorted(
                stocks.items(), key=lambda v: (v[0] != DOUBLE, v[0])
            ):
                if covers(gaps, inventory, height):
                    out.append((exit_board, inventory, ending_states))
        self.counts["boards_with_cover"] += bool(out)
        return tuple(out)

    def support(self, bits, word):
        starts = available(word)[0]
        return [
            (board, stock, options & starts)
            for board, stock, options in self.matches(bits)
            if options & starts
        ]

    def prepare(self, options):
        kept = {}
        for key, afterboards in options.items():
            bits, piece = key
            if not self.matches(bits):
                continue
            afters = {}
            ranks = []
            for after, tails in afterboards.items():
                good = []
                for tail in tails:
                    word = (piece, *tail["word"])
                    support = self.support(bits, word)
                    if not support:
                        continue
                    rank = (
                        -len({p[0] for p in support}),
                        -sum(p[2].bit_count() for p in support),
                    )
                    self.ranks[bits, word] = rank
                    ranks.append(rank)
                    good.append(tail)
                if good:
                    afters[after] = good
            if afters:
                kept[key] = afters
                self.proposals[key] = min(ranks)
        self.counts["supply_compatible_proposals"] = len(kept)
        return kept

    def proposal_rank(self, key):
        return self.proposals[key]

    def plan_rank(self, key):
        return self.ranks[key]

    def receipt(self, bits, word):
        support = self.support(bits, word)
        start, inventory, choices = min(
            support,
            key=lambda p: (
                p[1] != DOUBLE,
                -p[2].bit_count(),
                p[0],
                p[1],
            ),
        )
        hold, mask = unpack(next(indices(choices)))
        before_hold, before_mask, raw_stock = next(
            (prior_hold, prior_mask, raw_stock)
            for position in indices(self.exits[start])
            for prior_hold, prior_mask in (unpack(position),)
            for raw_stock, following in bag_inventory(prior_mask, REFILL)
            if (following or ALL) == mask
            and raw_stock + UNIT[prior_hold] - UNIT[hold] == inventory
        )
        tiles = cover_tiles(bits ^ start, inventory, board_height(bits))
        assert sum(m for m, _ in tiles) == bits ^ start
        assert sum(UNIT[piece] for _, piece in tiles) == inventory
        return dict(
            exit=start,
            inventory=inventory,
            tiles=tiles,
            hold=hold,
            bag_remainder=mask,
            previous_hold=before_hold,
            previous_bag_remainder=before_mask,
            raw_stock=raw_stock,
            exit_count=len({p[0] for p in support}),
            inventory_pairs=len(support),
            boundary_contexts=sum(p[2].bit_count() for p in support),
        )


def check_catalog(engine, guide, candidates):
    environment, rules = core(), shapes_and_kicks()
    checks = 0
    for row in candidates:
        bits, word = row["bits"], tuple(row["word"])
        board = full(bits)
        note = guide.receipt(bits, word)
        raw = arm_raw(word, note["hold"], note["bag_remainder"])
        moves = burst(
            engine, board, raw, note["hold"], 4, -1, [(word, row["steps"])], GOAL
        )
        if moves is None:
            raise ValueError("Public supply witness and native motif disagree")
        checks += replay(
            environment,
            515173,
            fixture(raw, note["hold"], 4, -1),
            raw,
            moves,
            board,
            rules,
        )
        assert sum(s["effect"][3] for s in moves) + moves[-1]["effect"][0] - 4 == 25
        row.update(
            stock=bits.bit_count(),
            holes=fast_holes(tuple(board)),
            height=board_height(bits),
            transfer=note,
        )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "verified", "transformed", "guided", "merged"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--one-unit-variance", action="store_true")
    args = parser.parse_args()
    if args.guided.exists() or args.merged.exists():
        parser.error("Choose fresh catalog paths")
    source_digest = digest(args.source)
    assert source_digest == read(args.verified)["inputs"]["actual"]
    transformed = read(args.transformed)
    assert transformed["goal"] == [list(r) for r in GOAL]
    origin = transformed["motifs"]
    guide = ExitGuide(exits_from(origin), args.one_unit_variance)
    print(
        "exit states",
        len(guide.exits),
        sum(x.bit_count() for x in guide.exits.values()),
        flush=True,
    )
    engine = load_rollout()
    frontier = endpoints(read(args.source))
    metrics = []
    for depth in range(len(GOAL) - 1, -1, -1):
        start = perf_counter()
        frontier, stats = native_layer(
            engine, frontier, depth, GOAL, guide if depth == 0 else None
        )
        metrics.append(dict(depth=depth, **stats))
        print(depth, dict(stats), round(perf_counter() - start, 3), flush=True)
    checked = check_catalog(engine, guide, frontier)
    base = dict(
        source_sha256=source_digest,
        transform_sha256=digest(args.transformed),
        goal=GOAL,
        depth_metrics=metrics,
        starting_exit_boards=len(guide.exits),
        one_unit_variance=args.one_unit_variance,
        counts=dict(guide.counts),
        verified_burst_locks=checked,
    )
    output(args.guided, dict(**base, motifs=frontier))
    merged = {
        (r["bits"], tuple(r["word"]), tuple(compact(s["board"]) for s in r["steps"])): r
        for r in [*origin, *frontier]
    }
    output(
        args.merged,
        dict(
            **base, new_routes=len(merged) - len(origin), motifs=list(merged.values())
        ),
    )
    print(
        "guided",
        len(frontier),
        "merged",
        len(merged),
        "verified locks",
        checked,
        guide.counts,
        flush=True,
    )
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
