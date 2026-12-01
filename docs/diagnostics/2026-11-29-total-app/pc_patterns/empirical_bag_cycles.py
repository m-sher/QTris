"""Measure scoring cycles that consume a continuous sequence of seven-bags."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from math import factorial
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from chain_audit import PIECES, shapes_and_kicks
from empirical_cycle_certificate import (
    MIRROR_PIECE,
    board_mirror,
    core,
    inputs,
    load_rollout,
    mirror_move,
    potential,
    replay,
    tight_cycle,
    transitions,
)

TARGET = Fraction(6, 5)


def cyclic(edges, nodes):
    starts, ends = edges[:, :2].T
    adjacency = coo_matrix(
        (np.ones(len(edges), dtype=bool), (starts, ends)), shape=(nodes, nodes)
    )
    _, group = connected_components(adjacency, directed=True, connection="strong")
    return edges[group[starts] == group[ends]]


def compact(edges):
    nodes, endpoints = np.unique(edges[:, :2], return_inverse=True)
    edges[:, :2] = endpoints.reshape(-1, 2)
    return len(nodes)


def bag_graph(rows, allow_reflection):
    nodes, sources = {}, {}

    def node(board, combo, held, reflected):
        if reflected:
            board, held = board_mirror(board), MIRROR_PIECE[held]
        return nodes.setdefault((board, combo, held), len(nodes))

    for i, row in enumerate(rows):
        if not (row.pieces_before[1] and row.pieces_after[1]):
            raise ValueError("A placement must consume exactly one active draw")
        for reflected in range(1 + allow_reflection):
            start = node(row.before, row.combo, row.pieces_before[1], reflected)
            end = node(row.after, row.effect[1], row.pieces_after[1], reflected)
            active = row.pieces_before[0]
            if reflected:
                active = MIRROR_PIECE[active]
            edge = (start, end, active, row.credit, int(row.perfect_clear))
            sources.setdefault(edge, (i, bool(reflected)))

    base = np.array([(*key, i) for i, key in enumerate(sources)])
    base = cyclic(base, len(nodes))
    n = compact(base)
    active = 1 << (base[:, 2] - 1)
    blocks = []
    for seen in range(127):
        permitted = (seen & active) == 0
        after = (seen | active[permitted]) % 127
        block = base[permitted].copy()
        block[:, 0] = block[:, 0] * 127 + seen
        block[:, 1] = block[:, 1] * 127 + after
        blocks.append(block)
    product = cyclic(np.vstack(blocks), n * 127)
    masks = np.unique(product[:, :2]) % 127
    n = compact(product)
    return masks, product, list(sources.values())


def solve(n, edges, target):
    u, v, _, credit, pc, _ = edges.T
    size = len(edges)
    flows = coo_matrix(
        (
            np.r_[-np.ones(size), np.ones(2 * size)],
            (np.r_[u, v, np.full(size, n)], np.tile(np.arange(size), 3)),
        ),
        shape=(n + 1, size),
    ).tocsr()
    res = linprog(
        pc if target else -credit,
        A_eq=flows,
        b_eq=np.r_[np.zeros(n), 1],
        A_ub=-credit[None, :] if target else None,
        b_ub=[-float(target)] if target else None,
        method="highs-ds",
    )
    if not res.success:
        raise ValueError(res.message)

    def rational(value):
        return Fraction(float(value)).limit_denominator(10**7)

    penalty = -1 / rational(res.ineqlin.marginals[0]) if target else Fraction(0)
    rate = (target - penalty * rational(res.fun)) if target else -rational(res.fun)
    return dict(
        penalty=str(penalty),
        priced_rate=str(rate),
        flow=[[int(i), str(rational(res.x[i]))] for i in np.flatnonzero(res.x > 1e-10)],
    )


def prove(n, edges, receipt, target):
    price = Fraction(receipt["penalty"])
    rate = Fraction(receipt["priced_rate"])
    assert price > 0 if target else price == 0
    weighed = [
        (int(u), int(v), int(w) * price.denominator - int(pc) * price.numerator)
        for u, v, _, w, pc, _ in edges
    ]
    scaled = rate * price.denominator
    p = potential(n, weighed, scaled)
    assert all(
        p[v] - p[u] >= scaled.denominator * w - scaled.numerator for u, v, w in weighed
    )
    flow = [Fraction(0)] * n
    mass = earned = pcs = Fraction(0)
    for i, amount in receipt["flow"]:
        u, v, _, w, pc, _ = edges[i].tolist()
        f = Fraction(amount)
        assert f > 0
        flow[u] -= f
        flow[v] += f
        mass += f
        earned += w * f
        pcs += pc * f
    assert not any(flow) and mass == 1 and earned - price * pcs == rate
    if target:
        assert earned == target
    return str(pcs if target else earned), tight_cycle(n, weighed, scaled, p)


def tight_bag_survival(edges, masks, cycle, rate):
    n = len(masks)
    weighed = edges[:, [0, 1, 3]]
    p = np.array(potential(n, weighed, rate))
    u, v, piece, score, _, _ = edges.T
    tight = p[v] - p[u] == rate.denominator * score - rate.numerator
    u, v, piece = u[tight], v[tight], piece[tight]
    adjacency = coo_matrix((np.ones(len(u), dtype=bool), (u, v)), shape=(n, n))
    _, group = connected_components(adjacency, directed=True, connection="strong")
    origin = next(int(edges[i, 0]) for i in cycle if masks[edges[i, 0]] == 0)
    keep = (group[u] == group[origin]) & (group[v] == group[origin])
    outgoing = defaultdict(lambda: defaultdict(set))
    for a, b, letter in zip(u[keep], v[keep], piece[keep], strict=True):
        outgoing[int(a)][int(letter)].add(int(b))

    @lru_cache(None)
    def one_bag(start):
        ways = Counter({start: 1})
        for _ in range(7):
            new = Counter()
            for subset, count in ways.items():
                reach = defaultdict(set)
                for node in subset:
                    for letter, destinations in outgoing[node].items():
                        reach[letter].update(destinations)
                for dest in reach.values():
                    new[frozenset(dest)] += count
            ways = new
        assert all(all(masks[v] == 0 for v in subset) for subset in ways)
        assert sum(ways.values()) <= factorial(7)
        return ways

    counts = Counter({frozenset({origin}): 1})
    totals = []
    for _ in range(8):
        new = Counter()
        for subset, count in counts.items():
            for dest, ways in one_bag(subset).items():
                new[dest] += count * ways
        counts = new
        totals.append(sum(counts.values()))
    return dict(
        component_nodes=int(np.sum(group == group[origin])),
        component_edges=int(sum(keep)),
        denominator_per_bag=factorial(7),
        compatible_word_counts=totals,
    )


def reset_join(word, positions, steps, env, rules):
    phases = {}
    for i, (board, held, combo) in enumerate(positions):
        partial = word[(i // 7) * 7 : i]
        key = board, held, combo, frozenset(partial)
        phases.setdefault(key, []).append(i)
    matches = []
    empty = (0,) * 40
    for source, _, _ in inputs():
        for game in json.loads(source.read_bytes())["episodes"]:
            prefix, events = [], game["trajectory"]
            for k, event in enumerate(events):
                current, held, *queue = event["pieces_before"]
                if k:
                    previous = events[k - 1]
                    board = tuple(previous["board"])
                    bank, combo = previous["effect"][:2]
                    partial = prefix[(len(prefix) // 7) * 7 :]
                    if bank >= 4:
                        for offset in phases.get(
                            (board, held, combo, frozenset(partial)), ()
                        ):
                            visible = tuple(
                                word[(offset + j) % len(word)] for j in range(6)
                            )
                            matches.append(
                                (
                                    visible != (current, *queue),
                                    k,
                                    game["seed"],
                                    offset,
                                    tuple(prefix),
                                    events[:k],
                                )
                            )
                prefix.append(current)
                if event["keys"][0] == 1 and not held:
                    prefix.append(queue[0])
    if not matches:
        return dict(matches=0)
    differs, k, seed, offset, consumed, prefix_events = min(
        matches, key=lambda m: m[:4]
    )
    prefix_bank = prefix_events[-1]["effect"][0]
    route = list(prefix_events)
    bank = prefix_bank
    for t in range(512 - k):
        i = (offset + t) % len(steps)
        event = steps[i]
        bank += event["effect"][0] - (steps[i - 1]["effect"][0] if i else 4)
        route.append({**event, "effect": [bank, *event["effect"][1:]]})
    tape = consumed + tuple(word[(offset + j) % len(word)] for j in range(512 - k + 6))
    assert all(
        len(set(tape[i : i + 7])) == len(tape[i : i + 7])
        for i in range(0, len(tape), 7)
    )
    assert replay(env, seed, (tape[:6], 0, 0, -1, -1), tape, route, empty, rules) == 512
    return dict(
        matches=len(matches),
        next_six_matching=sum(not m[0] for m in matches),
        prefix_seed=seed,
        prefix_locks=k,
        next_six_match=not differs,
        prefix_bank=prefix_bank,
        cycle_offset=offset,
        realized=sum(s["effect"][3] for s in route),
        payable=bank,
        locks=len(route),
        zero_garbage=True,
        breaks=0,
    )


def play_cycle(rows, edges, sources, cycle, env, rules):
    engine = load_rollout()
    word = tuple(int(edges[i, 2]) for i in cycle)

    assert len(word) % 7 == 0
    assert all(len(set(word[i : i + 7])) == 7 for i in range(0, len(word), 7))
    bank = 4
    steps, picks, positions = [], [], []
    initial = None
    for i in cycle:
        index, reflected = sources[edges[i, 5]]
        row = rows[index]
        keys, after = row.keys, row.after
        before, held = row.before, row.pieces_before[1]
        if reflected:
            before, after, held = (
                board_mirror(before),
                board_mirror(after),
                MIRROR_PIECE[held],
            )
            pieces = tuple(MIRROR_PIECE[x] for x in row.pieces_before)
            keys = mirror_move(engine, row, before, after, pieces, rules)
        if not keys:
            raise ValueError("No real keys for reflected edge")
        if initial is None:
            initial = (before, held, row.combo)
        positions.append((before, held, row.combo))
        bank += row.effect[0] - row.bank
        steps.append(dict(keys=keys, board=list(after), effect=[bank, *row.effect[1:]]))
        picks.append([row.seed, row.lock, reflected])
    board, held, combo = initial
    raw = tuple(word[i % len(word)] for i in range(len(steps) + 6))
    assert tuple(steps[-1]["board"]) == board and steps[-1]["effect"][1] == combo
    replay(env, 12177, (raw[:6], 0, held, 4, combo), raw, steps, board, rules)
    return dict(
        locks=len(steps),
        realized=sum(s["effect"][3] for s in steps),
        net_bank=bank - 4,
        pcs=sum(not any(s["board"]) for s in steps),
        initial_board=board,
        hold=held,
        combo=combo,
        active_word="".join(PIECES[i] for i in word),
        source_locks=picks,
        from_empty=reset_join(word, positions, steps, env, rules),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    old = json.loads(gzip.decompress(args.receipt.read_bytes())) if args.verify else {}
    env, rules = core(), shapes_and_kicks()
    rows, cohorts = transitions(inputs(), env, rules, include_empty=True)
    out = dict(cohorts=cohorts, graphs={})
    for name, reflect in [("as_played", False), ("with_reflections", True)]:
        masks, edges, sources = bag_graph(rows, reflect)
        n = len(masks)
        arm = out["graphs"][name] = dict(cyclic_nodes=n, cyclic_edges=len(edges))
        for case, target in [("maximum", None), ("minimum_pc_at_target", TARGET)]:
            proof = old["graphs"][name][case] if old else solve(n, edges, target)
            value, cycle = prove(n, edges, proof, target)
            arm[case] = dict(
                penalty=proof["penalty"],
                priced_rate=proof["priced_rate"],
                flow=proof["flow"],
                value=value,
            )
            if target is None:
                start = next(k for k, i in enumerate(cycle) if masks[edges[i, 0]] == 0)
                cycle = cycle[start:] + cycle[:start]
                arm["peak_cycle"] = play_cycle(rows, edges, sources, cycle, env, rules)
                arm["peak_component_supply"] = tight_bag_survival(
                    edges, masks, cycle, Fraction(value)
                )
    if old:
        assert json.loads(json.dumps(out)) == old
    else:
        with args.receipt.open("xb") as f:
            f.write(gzip.compress(json.dumps(out).encode(), mtime=0))


if __name__ == "__main__":
    main()
