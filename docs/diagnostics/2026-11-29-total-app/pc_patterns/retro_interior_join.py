"""Audit exact interior PC10 joins proposed by one-cell surface differences."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from time import perf_counter
import sys

from chain_audit import PIECES, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import digest, independent_step, ledger, lock_keys, public_roots
from retro_bellman import Budget, PIECE_UNITS, reveal_sequences, suffix_count
from retro_book import LOCKS, payable, revealed
from retro_drought_approach import (
    RATE,
    REASONS,
    STOCK,
    Move,
    Prefix,
    graph_word,
    production,
    witness,
)
from retro_merge import board_key
from retro_reentry import Reentry, load_rollout
from retro_rollout_helpers import load_graph


SEARCH_DEPTH = 6
LAST_INTERIOR = 8
MAX_WORD = (1 << 40) - 1
BANK_THRESHOLD = 4
TYPED = {"pc_book_cold", "pc_book_warm", "pc_book_salvage"}


def bits(word):
    while word:
        one = word & -word
        yield one
        word ^= one


def labels(book):
    groups = defaultdict(list)
    for node, (depth, board) in enumerate(book.nodes):
        assert not (sum(row.bit_count() for row in board) % 2) and len(board) <= 4
        if 0 < depth < LAST_INTERIOR and board:
            groups[graph_word(board)].append(node)
    return groups


def proxies(board, index):
    bottom = graph_word(board[-4:])
    extra = sum(r.bit_count() for r in board[:-4])
    if extra:
        matches = {}
        contacts = 0
        for bit in (1 << i for i in range(40)):
            candidate = bottom ^ bit
            if candidate not in index:
                continue
            contacts += 1
            if (extra + bottom.bit_count() - candidate.bit_count()) % 10 == 0:
                matches[candidate] = index[candidate]
        return "bottom_one_bit", matches, contacts
    if bottom in index:
        return "already_exact", {}, 0
    matches = {}
    for cell in bits(bottom):
        for empty in bits(MAX_WORD ^ bottom):
            candidate = bottom ^ cell ^ empty
            if candidate in index:
                matches[candidate] = index[candidate]
    return "one_relocated_cell", matches, len(matches)


def source_contexts(source, book, rules):
    real_index = {board for depth, board in book.nodes if 0 < depth < 10 and board}
    repeats, fallback = defaultdict(set), defaultdict(set)
    roots, games = [], []
    alignment_checks = Counter()
    for game in source["episodes"]:
        seed, trace = game["seed"], game["trajectory"]
        raw = tuple(map(PIECES.index, seed_draws(seed, game["locks"] + 17)))
        draw, seam = 0, 0
        intervals = []
        for i, board, bank, combo, pieces, remainder in public_roots(game, rules):
            visible = (pieces[0], *pieces[2:])
            assert visible == raw[draw : draw + 6]
            tape = raw[draw : draw + 17]
            destination = board_key(board)
            if destination in real_index:
                cells = graph_word(destination).bit_count()
                for n in range(1, min(i, SEARCH_DEPTH) + 1):
                    start = graph_word(trace[i - n - 1]["board"]) if i > n else 0
                    assert can_align(start, start.bit_count(), destination, cells, n)
                    alignment_checks["paths"] += 1
                    alignment_checks["with_clears"] += start.bit_count() + 4 * n > cells
            keep = lock_keys(trace[i]["keys"])
            draw += 1 + (keep[0] == 1 and not pieces[1])
            if not any(board):
                if i > seam:
                    intervals.append(i - seam)
                seam = i
            elif pieces[1] and bank >= BANK_THRESHOLD:
                word = board_key(board)
                reason = trace[i]["decision_reason"]
                signature = word, pieces[1], visible, remainder
                if word in real_index:
                    if reason in TYPED:
                        repeats[signature].add(seed)
                    elif reason in REASONS:
                        fallback[signature].add(seed)
                if reason in REASONS and i + LOCKS <= game["locks"]:
                    roots.append(
                        dict(
                            seed=seed,
                            lock=i + 1,
                            age=i - seam,
                            seam=seam,
                            board=tuple(board),
                            visible=visible,
                            remainder=remainder,
                            hold=pieces[1],
                            bank=bank,
                            combo=combo,
                            tape=tape,
                            exact=word in real_index,
                        )
                    )
        trailing = game["locks"] - seam
        if not any(trace[-1]["board"]):
            intervals.append(trailing)
            trailing = 0
        games.append(
            dict(
                seed=seed,
                longest_closed_gap=max(intervals, default=0),
                trailing_without_pc=trailing,
            )
        )
    common = set(repeats) & set(fallback)
    loose = (
        ("board_only", lambda s: s[0]),
        ("board_and_hold", lambda s: s[:2]),
        (
            "board_hold_preview_inventory_mask",
            lambda s: (*s[:2], tuple(sorted(s[2])), s[3]),
        ),
    )
    reuse = dict(
        typed_distinct=len(repeats),
        fallback_distinct=len(fallback),
        exact_context_overlap=len(common),
        overlap_across_distinct_seeds=sum(
            len(repeats[x] | fallback[x]) > 1 for x in common
        ),
        typed_contexts_repeat_across_seeds=sum(len(x) > 1 for x in repeats.values()),
        independent_fallback_context_repeats=sum(len(x) > 1 for x in fallback.values()),
        relaxed_overlap={
            name: len(set(map(key, repeats)) & set(map(key, fallback)))
            for name, key in loose
        },
        verified_alignment=alignment_checks,
    )
    return roots, games, reuse


@lru_cache(maxsize=100_000)
def lifted_masks(target, deletes):
    levels = len(target) + deletes
    lifted = []
    original = target[::-1]
    for places in combinations(range(levels), deletes):
        playable = iter(original)
        missing = set(places)
        lifted.append(
            sum(
                (1023 if i in missing else next(playable)) << (10 * i)
                for i in range(levels)
            )
        )
    return tuple(lifted)


def can_align(root_word, root_stock, target, target_stock, steps):
    removed, remainder = divmod(root_stock + 4 * steps - target_stock, 10)
    return (
        remainder == 0
        and 0 <= removed <= 4 * steps
        and root_word.bit_length() <= 10 * (len(target) + removed)
        and any(not root_word & ~mask for mask in lifted_masks(target, removed))
    )


def typed_ports(book, root, near, cap):
    original = graph_word(root["board"])
    stock = original.bit_count()
    branches = {(node, root["hold"]) for nodes in near.values() for node in nodes}
    ports, stamps = {}, []
    visible = root["visible"]
    for step in range(1, SEARCH_DEPTH + 1):
        options = set()
        for node, held in sorted(branches):
            for action in book.choices((node,), visible[step - 1], 1, held):
                new = action.states[0]
                depth, shape = book.nodes[new]
                if depth <= LAST_INTERIOR and shape:
                    options.add((new, action.held))
        if len(options) > cap:
            return ports, stamps, True
        branches = options
        port = {}
        for node, held in sorted(options):
            _, shape = book.nodes[node]
            word = graph_word(shape)
            if can_align(original, stock, shape, word.bit_count(), step):
                port.setdefault((word, held), []).append(node)
        ports[step] = port
        stamps.append((len(options), len(port)))
        if not options:
            break
    return ports, stamps, False


class AlignIndex:
    def __init__(self, book, ports):
        self.options = [
            (d, book.nodes[nodes[0]][1], word.bit_count())
            for d, layer in ports.items()
            for (word, _), nodes in layer.items()
        ]
        self._masks = {}

    def _lookup(self, length, stock):
        cache = length, stock
        if cache not in self._masks:
            masks = set()
            for stage, shape, cells in self.options:
                steps = stage - length
                if steps <= 0:
                    continue
                deleted, remainder = divmod(stock + 4 * steps - cells, 10)
                if remainder == 0 and 0 <= deleted <= 4 * steps:
                    masks.update(lifted_masks(shape, deleted))
            full = (1 << len(masks)) - 1
            ordered = tuple(sorted(masks))
            contains = defaultdict(int)
            for i, mask in enumerate(ordered):
                for bit in bits(mask):
                    contains[bit] |= 1 << i
            self._masks[cache] = full, contains
        return self._masks[cache]

    def supports(self, length, word):
        full, contains = self._lookup(length, word.bit_count())
        for bit in bits(word):
            full &= contains.get(bit, 0)
            if not full:
                break
        return bool(full)


def exact_joins(engine, book, root, ports, limit):
    if not any(ports.values()):
        return [], 0, False
    alignment = AlignIndex(book, ports)
    supports = lru_cache(maxsize=100_000)(alignment.supports)
    latest = max(d for d, p in ports.items() if p)
    layer = [Prefix(root["board"], root["hold"], root["bank"], root["combo"])]
    visible = root["visible"]
    matches, expanded = [], 0
    for d in range(1, latest + 1):
        active, tail = visible[d - 1], visible[d:]
        next_layer = {}
        for offset in range(0, len(layer), 96):
            parents = layer[offset : offset + 96]
            if len(parents) + expanded > limit:
                return matches, expanded, True
            expanded += len(parents)
            batch = engine.enumerate(
                [p.board for p in parents],
                [(active, p.hold, *tail, *([1] * (d - 1))) for p in parents],
                [p.bank for p in parents],
                [p.combo for p in parents],
            )
            for i, parent in enumerate(parents):
                for slot in range(batch.offsets[i], batch.offsets[i + 1]):
                    bank, combo, lines, attack, dead = map(int, batch.effects[slot])
                    if dead or bank < parent.bank:
                        continue
                    board = tuple(map(int, batch.boards[slot]))
                    word = graph_word(board_key(board))
                    if not word:
                        continue
                    held = int(batch.next_pieces[slot, 1])
                    target = ports.get(d, {}).get((word, held), ())
                    future = d < latest and supports(d, word)
                    if not target and not future:
                        continue
                    credit = (
                        parent.earned + attack + payable(bank) - payable(parent.bank)
                    )
                    identity = word, held, bank, combo
                    before = next_layer.get(identity)
                    if before and before[0].earned >= credit:
                        continue
                    keys = lock_keys(batch.keys[slot].tolist())
                    move = Move(board, held, bank, combo, lines, attack, keys)
                    prefix = Prefix(
                        board, held, bank, combo, credit, (*parent.trail, move)
                    )
                    next_layer[identity] = (prefix, target, future)
        matches.extend(
            (prefix, target)
            for prefix, targets, _ in next_layer.values()
            for target in targets
        )
        layer = [p for p, _, alive in next_layer.values() if alive]
        if not layer:
            break
    return matches, expanded, False


def suffix_inventory(planner, root, node, hold, steps):
    suffix = LOCKS - planner.book.nodes[node][0]
    tail = root["visible"][steps:]
    unseen = max(0, suffix - len(tail))
    mask = root["remainder"]
    known = sum(PIECE_UNITS[x] for x in (*tail[:suffix], hold))
    return sum(
        planner.oracle.inventory(node, known + sum(PIECE_UNITS[x] for x in more), True)
        for more, _ in reveal_sequences(mask, unseen)
    )


def inventory_ports(planner, root, ports):
    result = {}
    for d, layer in ports.items():
        keeps = {}
        for (word, held), nodes in layer.items():
            valid = [n for n in nodes if suffix_inventory(planner, root, n, held, d)]
            if valid:
                keeps[word, held] = valid
        result[d] = keeps
    return result


def quote(planner, root, prefix, node, budget):
    budget.check()
    suffix = LOCKS - planner.book.nodes[node][0]
    steps = len(prefix.trail)
    total = steps + suffix
    tail = root["visible"][steps:]
    unseen = max(0, suffix - len(tail))
    next_draws = min(steps, unseen)
    mask = root["remainder"]
    hurdle = RATE * total + STOCK * sum(r.bit_count() for r in root["board"])
    target = ceil(hurdle - 1e-9)
    worlds = suffix_count(mask, unseen)
    inventory_worlds = suffix_inventory(planner, root, node, prefix.hold, steps)
    supported, qualifying, credit = 0, 0, 0
    for new, remaining in (
        reveal_sequences(mask, next_draws) if inventory_worlds else ()
    ):
        budget.check()
        _, value, _, _ = planner.value(
            node,
            (*tail, *new),
            remaining,
            prefix.hold,
            prefix.bank,
            prefix.combo,
            target - prefix.earned,
            budget,
        )
        supported += value.completed
        qualifying += value.targeted
        credit += value.credit + prefix.earned * value.completed
    assert 0 <= qualifying <= supported <= inventory_worlds <= worlds
    return dict(
        node=node,
        bridge=prefix.trail,
        bridge_locks=steps,
        horizon=total,
        minimum_credit=target,
        worlds=worlds,
        completed_worlds=supported,
        inventory_worlds=inventory_worlds,
        qualifying_worlds=qualifying,
        mean_credit_over_wins=credit / supported if supported else None,
        expected_headroom=credit / worlds - hurdle if supported == worlds else None,
    )


def independent_bridge(root, moves, book, node, rules, environment):
    board, held, bank, combo = root["board"], root["hold"], root["bank"], root["combo"]
    original = root["visible"], held, board, bank, combo
    records = []
    for active, move in zip(root["visible"], moves):
        row = move.record()
        before = bank
        board, bank, combo, held = independent_step(
            list(board), active, held, bank, combo, row, rules
        )
        assert bank >= before and held == move.hold
        records.append(row)
    assert board_key(board) == book.nodes[node][1]
    production(environment, root["seed"], original, root["tape"], {"steps": records})
    d = len(records)
    next_preview = root["tape"][d : d + 6]
    next_mask = revealed(root["remainder"], root["tape"][6 : d + 6])
    return dict(
        steps=records,
        hold=held,
        graph_depth=book.nodes[node][0],
        joined_visible=next_preview,
        joined_remainder=next_mask,
        joined_bank=bank,
        joined_combo=combo,
    )


def study(book, planner, engine, raw, args, rules, environment):
    roots, games, reuse = source_contexts(raw, book, rules)
    old_index = labels(book)
    density = Counter()
    scans = []
    for r in roots:
        age = r["age"]
        mode, near, contacts = (
            ("already_exact", {}, 0) if r["exact"] else proxies(r["board"], old_index)
        )
        for group in (
            "all",
            *(
                tag
                for cutoff, tag in (
                    (10, "at_least_10"),
                    (40, "at_least_40"),
                    (100, "at_least_100"),
                )
                if age >= cutoff
            ),
        ):
            density[(group, "roots")] += 1
            density[(group, "same_board")] += r["exact"]
            if mode != "already_exact":
                density[(group, mode + "_roots")] += bool(near)
                density[(group, mode + "_geometry_contacts")] += bool(contacts)
        if not near or args.census_only:
            continue
        if args.seed and r["seed"] != args.seed:
            continue
        t = perf_counter()
        ports, stamps, virtual_limit = typed_ports(book, r, near, args.limit)
        inv_counts = None
        if args.inventory_prefilter:
            ports = inventory_ports(planner, r, ports)
            inv_counts = [len(layer) for layer in ports.values()]
        joins, expanded, physical_limit = exact_joins(
            engine, book, r, ports, args.limit
        )
        budget = Budget(300_000, perf_counter() + args.suffix_seconds)
        f = []
        timed = False
        try:
            for prefix, node in sorted(
                joins, key=lambda p: (-p[0].earned, len(p[0].trail), p[1])
            ):
                outcome = quote(planner, r, prefix, node, budget)
                f.append((prefix, outcome))
        except TimeoutError:
            timed = True
        paid = [q for _, q in f if q["qualifying_worlds"] == q["worlds"]]
        choice = max(
            paid, key=lambda x: (x["expected_headroom"], -x["horizon"]), default=None
        )
        row = dict(
            seed=r["seed"],
            lock=r["lock"],
            age=age,
            mode=mode,
            near_boards=len(near),
            root_exact_board=r["exact"],
            typed_geometry=stamps,
            inventory_ports=inv_counts,
            physical_joins=len(joins),
            first_physical_depth=min((len(p.trail) for p, _ in joins), default=None),
            evaluated=len(f),
            has_public_support=any(x["completed_worlds"] for _, x in f),
            has_inventory_support=any(x["inventory_worlds"] for _, x in f),
            guaranteed_pc=any(x["completed_worlds"] == x["worlds"] for _, x in f),
            guaranteed_paid=len(paid),
            parents_expanded=expanded,
            virtual_limit=virtual_limit,
            physical_limit=physical_limit,
            suffix_limit=timed,
            milliseconds=(perf_counter() - t) * 1000,
        )
        if joins:
            prefix, node = joins[0]
            steps, node = (
                (choice["bridge"], choice["node"]) if choice else (prefix.trail, node)
            )
            row["exact_join"] = independent_bridge(
                r, steps, book, node, rules, environment
            )
        if choice:
            original = r["visible"], r["hold"], list(r["board"]), r["bank"], r["combo"]
            route = witness(planner, choice, r["tape"], r["remainder"], original, rules)
            production(environment, r["seed"], original, r["tape"], route)
            game = next(g for g in raw["episodes"] if g["seed"] == r["seed"])
            start = r["lock"] - 1
            control = ledger(
                game["trajectory"][start : start + choice["horizon"]], r["bank"]
            )
            row["best"] = dict(
                **{k: v for k, v in choice.items() if k != "bridge"},
                follow=route,
                baseline=control,
                stock_adjusted_delta=route["credit"]
                - control["credit"]
                - STOCK * control["ending_cells"],
            )
        scans.append(row)
        if len(scans) % 100 == 0:
            print("scanned", len(scans), flush=True)
        if choice:
            print(
                "qualified",
                row["seed"],
                row["lock"],
                choice["horizon"],
                row["best"]["stock_adjusted_delta"],
                flush=True,
            )
    return dict(
        graph_by_depth=dict(Counter(d for d, _ in book.nodes)),
        distinct_occupied_boards=len({b for _, b in book.nodes if b}),
        edges=sum(len(v) for v in book.edges.values()),
        reuse=reuse,
        games=games,
        coverage={
            tag: {k: n for (g, k), n in density.items() if g == tag}
            for tag in ("all", "at_least_10", "at_least_40", "at_least_100")
        },
        scans=scans,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "closure", "overlay", "native", "source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--census-only", action="store_true")
    p.add_argument("--limit", type=int, default=2500)
    p.add_argument("--suffix-seconds", type=float, default=0.3)
    p.add_argument("--inventory-prefilter", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output")
    receipts = {
        q.name: digest(q)
        for q in (args.book, args.closure, args.overlay, args.native, args.source)
    }
    raw = json.loads(args.source.read_bytes())
    assert not raw.get("pressure")
    assert (
        raw["book_sha256"],
        raw["overlay_sha256"],
        raw["boundary_overlay_sha256"],
    ) == tuple(receipts[q.name] for q in (args.book, args.closure, args.overlay))
    book = load_graph(args.book, args.closure, args.overlay)
    planner = None if args.census_only else Reentry(book, args.native)
    try:
        report = study(
            book,
            planner,
            None if args.census_only else load_rollout(),
            raw,
            args,
            shapes_and_kicks(),
            None if args.census_only else core(),
        )
    finally:
        if planner:
            planner.close()
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(
            dict(
                hashes=receipts,
                limit=args.limit,
                inventory_prefilter=args.inventory_prefilter,
                **report,
            ),
            f,
            separators=(",", ":"),
        )
        f.write("\n")
    print(
        report["coverage"], report["reuse"], "scans", len(report["scans"]), flush=True
    )


if __name__ == "__main__":
    main()
