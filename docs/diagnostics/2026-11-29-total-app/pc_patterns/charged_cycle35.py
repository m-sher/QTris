"""Find cycles through two fixed high-credit burst catalogs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from chain_audit import shapes_and_kicks
from combo_refill_motif import board_height, compact, full
from combo_refill_play import ALL, burst, fixture
from known_book_keycheck import core
from pc10_early_pc5 import output, read, replay
from public_streak_teacher import native_step
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_tile_order import covers
from single_t_triple_inventory import UNIT, bag_inventory, components_fit, piece_types


STOCK = sum(14 * n for n in UNIT)
BRIDGE = (10, 14)
BRIDGE_NODE_CAP = 5_000
GOALS = (
    ((1, 3, 1),) * 5 + ((3, 2, 14),),
    ((1, 3, 1),) * 3 + ((1, 2, 4), (2, 2, 8)),
)


def read_catalogs(paths):
    catalogs = []
    for family, path in enumerate(paths):
        payload = read(path)
        if tuple(map(tuple, payload["goal"])) != GOALS[family]:
            raise ValueError("Unexpected charged burst score specification")
        motifs = payload["motifs"]
        for motif in motifs:
            exit_bits = compact(motif["steps"][-1]["board"])
            expected_spend = 10 * sum(r[0] for r in GOALS[family]) - 4 * len(
                GOALS[family]
            )
            if motif["bits"].bit_count() - exit_bits.bit_count() != expected_spend:
                raise ValueError(
                    "Motif material does not match the score specification"
                )
            motif["exit"] = exit_bits
            motif["word"] = tuple(motif["word"])
        catalogs.append(motifs)
    return catalogs


def geom_graph(catalogs):
    low = [{m["exit"] for m in catalog} for catalog in catalogs]
    nodes = sorted((i, bits) for i, masks in enumerate(low) for bits in masks)
    graph = {node: set() for node in nodes}
    labels = defaultdict(list)
    filters = []
    for family, locks in enumerate(BRIDGE):
        starts = defaultdict(list)
        for index, motif in enumerate(catalogs[1 - family]):
            starts[motif["bits"]].append((motif["exit"], index))
        counts = Counter()
        for exit_bits, target in product(sorted(low[family]), sorted(starts)):
            counts["pairs"] += 1
            if (
                exit_bits & ~target
                or target.bit_count() - exit_bits.bit_count() != 4 * locks
            ):
                continue
            counts["subset_material"] += 1
            gap = target ^ exit_bits
            if not components_fit(gap):
                continue
            counts["components"] += 1
            if not covers(gap, STOCK, board_height(target)):
                continue
            counts["covered"] += 1
            source = family, exit_bits
            for target_exit, route in starts[target]:
                dest = 1 - family, target_exit
                graph[source].add(dest)
                labels[source, dest].append(route)
        filters.append(dict(counts))
    return graph, labels, filters


def components(graph):
    reverse = {node: set() for node in graph}
    for source, children in graph.items():
        for child in children:
            reverse[child].add(source)

    seen, order = set(), []
    for root in graph:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(graph[root]))]
        while stack:
            node, children = stack[-1]
            nxt = next(children, None)
            if nxt is None:
                order.append(node)
                stack.pop()
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(graph[nxt])))

    seen, groups = set(), []
    for root in reversed(order):
        if root in seen:
            continue
        group, todo = {root}, [root]
        seen.add(root)
        while todo:
            for prev in reverse[todo.pop()] - seen:
                seen.add(prev)
                group.add(prev)
                todo.append(prev)
        groups.append(tuple(sorted(group)))
    return sorted(groups, key=lambda g: (-len(g), g))


@lru_cache(maxsize=160_000)
def burst_outcomes(word, mask, held):
    if not word:
        return {(mask, held): ()}
    desired = word[0]
    options = {}
    for active in piece_types(mask):
        if active != desired and held != desired:
            continue
        remainder = (mask ^ (1 << (active - 1))) or ALL
        reserve = held if desired == active else active
        for end, suffix in burst_outcomes(word[1:], remainder, reserve).items():
            options.setdefault(end, (active, *suffix))
    return options


@lru_cache(maxsize=None)
def draw_stocks(mask, locks):
    return {remain: stock for stock, remain in bag_inventory(mask, locks)}


def audit_draw_stocks():
    @lru_cache(maxsize=None)
    def ordered(mask, locks):
        if not locks:
            return {(mask, 0)}
        return {
            (end, stock + UNIT[active])
            for active in piece_types(mask)
            for end, stock in ordered((mask ^ (1 << (active - 1))) or ALL, locks - 1)
        }

    for mask, length in product(range(1, ALL + 1), (10, 14, 35)):
        if set(draw_stocks(mask, length).items()) != ordered(mask, length):
            raise ValueError("Ordered bag recurrence disagrees with bridge inventory")
    return ALL * 3


@lru_cache(maxsize=85_000)
def bridge_outcomes(gap, height, locks, mask, held):
    ends = set()
    for remaining, consumed in draw_stocks(mask, locks).items():
        accessible = consumed + UNIT[held]
        for reserve in range(1, 8):
            if accessible & (15 * UNIT[reserve]) and covers(
                gap, accessible - UNIT[reserve], height
            ):
                ends.add((remaining, reserve))
    return tuple(sorted(ends))


def assess(pair, catalogs):
    a_index, b_index = pair
    a, b = catalogs[0][a_index], catalogs[1][b_index]
    gap10 = b["bits"] ^ a["exit"]
    gap14 = a["bits"] ^ b["exit"]
    h10, h14 = board_height(b["bits"]), board_height(a["bits"])
    counters, samples = [Counter() for _ in range(7)], defaultdict(list)
    a_words = defaultdict(list)
    for m, h in product(range(1, ALL + 1), range(1, 8)):
        for end, _ in burst_outcomes(a["word"], m, h).items():
            a_words[m, h].append(end)
    for (mask, held), ends_a in a_words.items():
        counter = counters[7 - mask.bit_count()]
        counter["a_root_states"] += 1
        bridged, second, some, hold, close = False, False, False, False, False
        for mid_a in ends_a:
            for before_b in bridge_outcomes(gap10, h10, 10, *mid_a):
                bridged = True
                for mid_b in burst_outcomes(b["word"], *before_b):
                    second = True
                    ending = bridge_outcomes(gap14, h14, 14, *mid_b)
                    if not ending:
                        continue
                    some = True
                    for end in ending:
                        hold |= end[1] == held
                        close |= end == (mask, held)
                        counter["closed_classes"] += end == (mask, held)
                        samples[7 - mask.bit_count()].append(
                            ((mask, held), mid_a, before_b, mid_b, end)
                        )
        counter["bridge10_root_states"] += bridged
        counter["burst_b_root_states"] += second
        counter["phase_root_states"] += some
        counter["hold_root_states"] += hold
        counter["mask_hold_root_states"] += close
    return [dict(c) for c in counters], dict(samples)


def lifted_graph(catalogs, labels, groups):
    graph = {}
    edges = Counter()
    label_count = 0
    for group in groups:
        if len(group) <= 1:
            continue
        for source, target in product(group, repeat=2):
            family, start = source
            locks = BRIDGE[family]
            for index in labels.get((source, target), ()):
                motif = catalogs[1 - family][index]
                gap = motif["bits"] ^ start
                height = board_height(motif["bits"])
                used = False
                handoffs = defaultdict(list)
                for m, h in product(range(1, ALL + 1), range(1, 8)):
                    outcomes = burst_outcomes(motif["word"], m, h)
                    if outcomes:
                        initial_phase = (7 - m.bit_count() - locks) % 7
                        handoffs[initial_phase].append((m, h, outcomes))
                for mask in range(1, ALL + 1):
                    stocks = draw_stocks(mask, locks)
                    for m, reserve, outcomes in handoffs[7 - mask.bit_count()]:
                        if m not in stocks:
                            continue
                        for held in range(1, 8):
                            accessible = stocks[m] + UNIT[held]
                            if not accessible & (15 * UNIT[reserve]):
                                continue
                            if not covers(gap, accessible - UNIT[reserve], height):
                                continue
                            used = True
                            node = (*source, mask, held)
                            successors = {(*target, *end) for end in outcomes}
                            graph.setdefault(node, set()).update(successors)
                            for nxt in successors:
                                graph.setdefault(nxt, set())
                label_count += 1
                edges["supported_labels"] += used
    strong = components(graph)
    cyclic = [g for g in strong if len(g) > 1]
    longest = dag_depth(graph)
    if bool(cyclic) != (longest is None):
        raise ValueError("Topological and SCC cycle checks disagree")
    return dict(
        labels=label_count,
        supported_labels=edges["supported_labels"],
        states=len(graph),
        arcs=sum(map(len, graph.values())),
        component_sizes=Counter(map(len, strong)),
        cyclic_components=cyclic,
        longest_path_arcs=longest,
    )


def dag_depth(graph):
    incoming = dict.fromkeys(graph, 0)
    distance = dict.fromkeys(graph, 0)
    for children in graph.values():
        for node in children:
            incoming[node] += 1
    ready = [node for node, degree in incoming.items() if not degree]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for child in graph[node]:
            distance[child] = max(distance[child], distance[node] + 1)
            incoming[child] -= 1
            if not incoming[child]:
                ready.append(child)
    return max(distance.values(), default=0) if visited == len(graph) else None


def physical_bridge(engine, start, target, before, after, bank, combo):
    height = board_height(target)
    end_mask, end_hold = after
    work, capped = 0, False

    def stock_fits(board, mask, reserve):
        gap = target ^ board
        packed = draw_stocks(mask, gap.bit_count() // 4).get(end_mask)
        if packed is None:
            return False
        available = packed + UNIT[reserve]
        return bool(available & (15 * UNIT[end_hold])) and covers(
            gap, available - UNIT[end_hold], height
        )

    @lru_cache(maxsize=30_000)
    def visit(board, mask, reserve):
        nonlocal work, capped
        if board == target:
            return ((), ()) if (mask, reserve) == after else None
        if not stock_fits(board, mask, reserve):
            return None
        if work >= BRIDGE_NODE_CAP:
            capped = True
            return None
        work += 1
        active = piece_types(mask)
        batch = engine.enumerate(
            [full(board)] * len(active),
            [[p, reserve, 1, 1, 1, 1, 1] for p in active],
            [bank] * len(active),
            [combo if board == start else -1] * len(active),
        )
        for i, piece in enumerate(active):
            refined = (mask ^ (1 << (piece - 1))) or ALL
            visited = set()
            for slot in range(batch.offsets[i], batch.offsets[i + 1]):
                if batch.effects[slot].tolist() != [bank, -1, 0, 0, 0]:
                    continue
                geom = compact(batch.boards[slot])
                held = int(batch.next_pieces[slot, 1])
                if geom & ~target or (geom, held) in visited:
                    continue
                visited.add((geom, held))
                result = visit(geom, refined, held)
                if result:
                    steps, raw = result
                    return (native_step(batch, slot), *steps), (piece, *raw)
        return None

    route = visit(start, *before)
    return route, dict(
        status="witness" if route else "cap" if capped else "exhausted", visited=work
    )


def physical_pairs(catalogs, pairs):
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    receipts, partial_witnesses = [], []

    @lru_cache(maxsize=None)
    def search(start, target, before, after, bank, combo):
        return physical_bridge(engine, start, target, before, after, bank, combo)

    def verify(start, root, steps, raw, end_state, end_board, combo, locks):
        generated = sum(m["effect"][3] for m in steps)
        final_bank, final_combo = steps[-1]["effect"][:2]
        remaining = root[0]
        for active in raw:
            bit = 1 << (active - 1)
            if not remaining & bit:
                raise ValueError("The constructed tape violates seven-bag")
            remaining = (remaining ^ bit) or ALL
        actual = (
            (remaining, steps[-1]["hold"]),
            len(steps),
            compact(steps[-1]["board"]),
            generated,
            final_bank,
            final_combo,
        )
        if actual != (end_state, locks, end_board, 34, 15, combo):
            raise ValueError("The witness failed to reach its promised state or score")
        padded = (*raw, *piece_types(remaining), *range(1, 8))
        checked = replay(
            environment,
            515173,
            fixture(padded, root[1], 4, -1),
            padded,
            steps,
            full(start),
            rules,
        )
        return dict(
            raw=raw,
            steps=steps,
            verified_locks=checked,
            generated=generated,
            net_payable_bank=final_bank - 4,
            stock_delta=end_board.bit_count() - start.bit_count(),
        )

    for pair in pairs:
        a, b = (catalogs[f][i] for f, i in enumerate(pair["routes"]))
        partial = None
        for boundaries in pair["boundaries_by_phase"].values():
            for root, after_a, before_b, after_b, ending in boundaries:
                first = burst_outcomes(a["word"], *root)[after_a]
                second = burst_outcomes(b["word"], *before_b)[after_b]
                bridge10, proof10 = search(
                    a["exit"], b["bits"], tuple(after_a), tuple(before_b), 10, 5
                )
                bridge14, proof14 = search(
                    b["exit"], a["bits"], tuple(after_b), tuple(ending), 15, 4
                )
                result = dict(
                    routes=pair["routes"],
                    boundaries=[root, after_a, before_b, after_b, ending],
                    bridge10=proof10,
                    bridge14=proof14,
                )
                if bridge10 and (bridge14 or partial is None):
                    first_steps = burst(
                        engine,
                        full(a["bits"]),
                        first,
                        root[1],
                        4,
                        -1,
                        [(a["word"], a["steps"])],
                        GOALS[0],
                    )
                    second_steps = burst(
                        engine,
                        full(b["bits"]),
                        (*second, 1),
                        before_b[1],
                        10,
                        -1,
                        [(b["word"], b["steps"])],
                        GOALS[1],
                    )
                    if first_steps and second_steps:
                        steps = (*first_steps, *bridge10[0], *second_steps)
                        raw = (*first, *bridge10[1], *second)
                        if partial is None:
                            partial = dict(
                                routes=pair["routes"],
                                boundaries=[root, after_a, before_b, after_b],
                                **verify(
                                    a["bits"],
                                    root,
                                    steps,
                                    raw,
                                    tuple(after_b),
                                    b["exit"],
                                    4,
                                    21,
                                ),
                            )
                        if bridge14:
                            result["closure"] = verify(
                                a["bits"],
                                root,
                                (*steps, *bridge14[0]),
                                (*raw, *bridge14[1]),
                                tuple(ending),
                                a["bits"],
                                -1,
                                35,
                            )
                receipts.append(result)
        if partial:
            partial_witnesses.append(partial)
    return dict(
        transactions=receipts,
        partial_witnesses=partial_witnesses,
        unique_bridge_searches=search.cache_info().currsize,
    )


def study(paths):
    catalogs = read_catalogs(paths)
    graph, labels, filters = geom_graph(catalogs)
    groups = components(graph)
    pairs = sorted(
        {
            (a_index, b_index)
            for (a_low, b_low), b_routes in labels.items()
            if a_low[0] == 0 and (b_low, a_low) in labels
            for a_index, b_index in product(labels[b_low, a_low], b_routes)
        }
    )
    pairs_by_index = []
    for pair in pairs:
        counts, samples = assess(pair, catalogs)
        pairs_by_index.append(
            dict(routes=pair, counts_by_phase=counts, boundaries_by_phase=samples)
        )
        print(pair, sum(c.get("closed_classes", 0) for c in counts), flush=True)
    state_graph = lifted_graph(catalogs, labels, groups)
    print("hold and bag SCC", state_graph, flush=True)
    return dict(
        inputs={p.name: digest(p) for p in paths},
        catalogs=[
            dict(
                routes=len(c),
                armed=len({m["bits"] for m in c}),
                exits=len({m["exit"] for m in c}),
            )
            for c in catalogs
        ],
        filters=filters,
        independent_draw_stocks_checked=audit_draw_stocks(),
        components=groups,
        graph=[
            dict(source=s, dest=d, catalog_routes=routes)
            for (s, d), routes in sorted(labels.items())
        ],
        pairs=pairs_by_index,
        lifted=state_graph,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("single_t", "two_t", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--inventory-input", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    paths = args.single_t, args.two_t
    evidence = read(args.inventory_input) if args.inventory_input else study(paths)
    if evidence["inputs"] != {p.name: digest(p) for p in paths}:
        raise ValueError("The inventory receipt names different physical catalogs")
    evidence["physical"] = physical_pairs(read_catalogs(paths), evidence["pairs"])
    output(args.output, evidence)


if __name__ == "__main__":
    main()
