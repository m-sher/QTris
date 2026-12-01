"""Discover missing six-lock finish branches on lawful early development supplies."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from unittest.mock import patch

from burst_depth4_anytime_pilot import (
    BURST,
    CATALOG,
    SOURCE,
    BurstDepth4Overlay,
    cases,
    cpu_metadata,
)
from live_single_burst_union import profiles_by_depth
from live_tsd_union import NINTH, allocate, digest
from ranked_burst_anchors import evaluate, used_edges
from verify_burst_depth4_indexed import compile_indexed
from wild_h7_book_graft import (
    Graft,
    SOURCES,
    full,
    geometry,
    load,
    replay_normalized_effects,
    save,
)

from burst_depth4_public import empty_contexts
from chain_audit import payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from combo_refill_play import fixture, replay
from public_pressure_verify import move_board
from retro_book import revealed
from retro_cold import NativePublic
from revealed_survival_audit import offers
from terminal_index_benchmark import install
from terminal_tsd_pc2 import pack
from terminal_tsd_pc2_public import closed2649
from visible_survival_audit import core, real_replay
from wild_terminal_benchmark import CAPPED
import retro_warm


TARGET = 12
BEAM = 12
FIRST_PER_HOLD = 3
SAMPLED = 2
LIMIT = 24
MAX_ROUTES_PER_ANCHOR = 4
DOMAIN = "qtris-depth4-supply-discovery-v1"


@lru_cache(maxsize=32768)
def surface(board):
    heights = [
        len(board)
        - next((j for j, row in enumerate(board) if row & 1 << x), len(board))
        for x in range(10)
    ]
    holes = sum(heights) - sum(r.bit_count() for r in board)
    rough = sum(abs(a - b) for a, b in zip(heights, heights[1:]))
    return 3 * holes + len(board) * 2 + rough


def placements(book, node, active, hand, path):
    for swap in range(1 + (hand != active)):
        kind, held = (hand, active) if swap else (active, hand)
        for (end, lines, base), keys in book.edges.get((node, kind, bool(swap)), ()):
            board = book.nodes[end][1]
            if not lines and not base and len(board) <= 4:
                yield end, held, (*path, tuple(keys))


def priority(book, state):
    node, held, path = state
    return surface(book.nodes[node][1]), sum(map(len, path)), path, held, node


def first_choices(book, visible, hold):
    groups = defaultdict(list)
    for root in book.roots:
        for state in placements(book, root, visible[0], hold, ()):
            groups[state[2][0][0] == 1].append(state)
    for states in groups.values():
        states.sort(key=lambda st: priority(book, st))
        size = min(len(states), 13)
        for i in sorted({0, (size - 1) // 3, 2 * (size - 1) // 3})[:FIRST_PER_HOLD]:
            yield states[i]


def alternative_prefixes(book, visible, hold, old_anchors):
    used = set()
    for first in first_choices(book, visible, hold):
        layer = [first]
        for active in visible[1:4]:
            next_layer = {}
            for node, hand, path in layer:
                for addition in placements(book, node, active, hand, path):
                    dest, reserve, _ = addition
                    pair = (dest, reserve)
                    prior = next_layer.get(pair)
                    if prior is None or priority(book, addition) < priority(
                        book, prior
                    ):
                        next_layer[pair] = addition
            ordered = sorted(next_layer.values(), key=lambda s: priority(book, s))
            layer = (
                ordered[:BEAM]
                if not ordered or book.nodes[ordered[0][0]][0] < 4
                else ordered
            )
        for candidate in layer:
            node, hand, _ = candidate
            if (node, hand) in used or node in old_anchors:
                continue
            used.add((node, hand))
            yield candidate
            break


def sampled_worlds(seed, lock, tape, remainder):
    def check(follow, mask):
        for p in follow:
            assert p in offers(mask)
            mask = revealed(mask, [p])
        return mask

    actual = tuple(tape[6:10])
    worlds = [dict(name="actual", raw=tuple(tape), mask=check(actual, remainder))]
    seen = {actual}
    rng = Random(
        int.from_bytes(sha256(f"{DOMAIN}/{seed}/{lock}".encode()).digest(), "big")
    )
    while len(worlds) <= SAMPLED:
        mask = remainder
        tail = []
        for _ in range(4):
            piece = rng.choice(offers(mask))
            tail.append(piece)
            mask = revealed(mask, [piece])
        tag = tuple(tail)
        if tag in seen:
            continue
        seen.add(tag)
        visible_end = mask
        while len(tail) < 10:
            reveal = offers(mask)[0]
            tail.append(reveal)
            mask = revealed(mask, [reveal])
        worlds.append(
            dict(name=f"draw{len(worlds)}", raw=(*tape[:6], *tail), mask=visible_end)
        )
    return worlds


def check_prefix(path, raw, hand, rules):
    board = [0] * 40
    for active, keys in zip(raw[:4], path, strict=True):
        board, lines, _, swap = move_board(board, active, hand, keys, rules)
        assert not lines and not any(board[:-4])
        if swap:
            hand = active
    return pack(board), hand


def h6(packed, engine):
    @lru_cache(maxsize=16384)
    def check(node, raw, hand, remainder):
        _, forecast = packed.decide(
            (node,),
            raw,
            remainder,
            hand,
            4,
            -1,
            TARGET,
            deadline=perf_counter() + 0.6,
            nodes=10_000_000,
        )
        assert forecast["stopped"] is None and forecast["total_future_suffixes"] == 1
        if forecast["target_suffixes"]:
            return "book", None
        result = engine.solve(
            full(packed.book.nodes[node][1]),
            raw,
            hand,
            4,
            -1,
            locks=6,
            min_credit=TARGET,
            deadline=perf_counter() + 0.22,
            max_nodes=10_000_000,
        )
        if result.status in CAPPED:
            result = engine.solve(
                full(packed.book.nodes[node][1]),
                raw,
                hand,
                4,
                -1,
                locks=6,
                min_credit=TARGET,
                deadline=perf_counter() + 1.2,
                max_nodes=20_000_000,
            )
        assert result.status not in CAPPED
        if result.plan is not None and any(
            not any(s.board) for s in result.plan.steps[:-1]
        ):
            return "early_empty", None
        return result.status, result.plan

    return check


def rank_targets(votes, seen):
    candidates = []
    for mask, successes in votes.items():
        roots = {(p["seed"], p["lock"]) for p in successes}
        groups = {seed for seed, _ in roots}
        trials = seen[mask]
        candidates.append(
            dict(
                mask=mask,
                seeds=len(groups),
                roots=len(roots),
                trials=trials,
                wins=len(successes),
            )
        )
    candidates.sort(
        key=lambda r: (
            -r["seeds"],
            -r["roots"],
            -r["wins"] / r["trials"],
            -r["wins"],
            r["mask"],
        )
    )
    return candidates[:LIMIT]


def discover(library, tables, cache, receipt, catalog):
    mapped = install(library, tables, 3, 22, tables / "physical6-b22.bin", True)
    assert {d: len(layer[0]) for d, layer in mapped.items()} == {1: 100, 2: 13626, 3: 0}
    native = ColumnPC(library)
    index, _ = compile_indexed(cache)
    indexed = retro_warm.load_library(index)
    overlay = BurstDepth4Overlay()
    with (
        cpu_metadata(),
        patch.object(retro_warm, "inventory_profiles", profiles_by_depth),
    ):
        _, packed, _, _ = allocate(overlay, verify_cpu=True)
    book = packed.book
    old_anchors = set(overlay.catalog["discovery"]["anchors"])
    old_nodes = {
        i
        for i, (d, b) in enumerate(book.nodes)
        if d == 4 and len(b) <= 4 and pack(full(b)) in old_anchors
    }
    assert len(old_nodes) == len(old_anchors) == 393
    games = [g for p in SOURCES for g in load(p)["episodes"]]
    sources = {g["seed"]: g for g in games}
    assert len(games) == len(sources) == 24
    assert all(not (g["own_death"] or g["censored"] or g["breaks"]) for g in games)
    rules, env = shapes_and_kicks(), core()
    stats, counts, votes = Counter(), Counter(), defaultdict(list)
    samples = []
    with NativePublic(indexed, packed) as old:
        check = h6(old, native)
        for game in games:
            for i, tape, context in empty_contexts(game):
                boardless, mask, hold, bank, combo = context
                assert boardless == tape[:6]
                worlds = sampled_worlds(game["seed"], i + 1, tape, mask)
                stats["roots"] += 1
                selected = list(alternative_prefixes(book, boardless, hold, old_nodes))
                assert len({row[2][0] for row in selected}) == len(selected)
                stats["roots_with_prefix"] += bool(selected)
                stats["roots_with_two_prefixes"] += len(selected) >= 2
                stats["prefixes"] += len(selected)
                root = dict(
                    seed=game["seed"],
                    lock=i + 1,
                    start_hold=hold,
                    bank=bank,
                    combo=combo,
                    world_tapes=worlds,
                    candidates=[],
                )
                for node, held, path in selected:
                    anchor = pack(full(book.nodes[node][1]))
                    assert check_prefix(path, boardless, hold, rules) == (anchor, held)
                    row = dict(mask=anchor, hold=held, prefix=path, worlds={})
                    for world in worlds:
                        raw = tuple(world["raw"][4:10])
                        label, answer = check(node, raw, held, world["mask"])
                        counts[anchor] += 1
                        stats[label] += 1
                        stats[f"{world['name']}/{label}"] += 1
                        row["worlds"][world["name"]] = label
                        if answer is not None:
                            assert label == "certified"
                            votes[anchor].append(
                                dict(
                                    seed=game["seed"],
                                    lock=i + 1,
                                    prefix=path,
                                    tail=tuple(s.keys for s in answer.steps),
                                    credit=answer.credit,
                                    tape=world["raw"],
                                    world=world["name"],
                                    context=context,
                                )
                            )
                            row["worlds"][world["name"]] = dict(
                                status=label, credit=answer.credit
                            )
                    root["candidates"].append(row)
                samples.append(root)
            print(
                "discovery",
                game["seed"],
                {n: stats[n] for n in ("roots", "prefixes", "book", "certified")},
                flush=True,
            )
        stats["unique_queries"] = check.cache_info().misses
    rank = rank_targets(votes, counts)
    assert rank
    stats["supported_anchors"] = len(votes)
    stats["tested_anchors"] = len(counts)
    stats["new_roots"] = len(
        {(p["seed"], p["lock"]) for opts in votes.values() for p in opts}
    )
    probe = dict(
        domain=DOMAIN,
        seeds=sorted(sources),
        sources={p.name: digest(p) for p in (*SOURCES, CATALOG, BURST, NINTH)},
        libs={"h6": digest(library), "book": digest(index)},
        tables={
            n: digest(tables / n)
            for n in ("physical2", "physicalwords2", "physical6-b22.bin")
        },
        totals=stats,
        ranking=rank,
        samples=samples,
    )
    save(receipt, probe)

    inventory, routes = {}, []
    for row in rank:
        opts = sorted(
            votes[row["mask"]],
            key=lambda s: (
                -s["credit"],
                s["world"] != "actual",
                s["seed"],
                s["lock"],
                s["prefix"],
                s["tail"],
            ),
        )
        seen = set()
        for candidate in opts:
            path = (*candidate["prefix"], *candidate["tail"])
            tape = candidate["tape"]
            h, b, c = candidate["context"][2:]
            physical, effects = geometry(path, tape, h, b, c, rules)
            assert pack(full(physical[4][1])) == row["mask"]
            assert (
                sum(s["effect"][3] for s in effects)
                + payable(effects[-1]["effect"][0])
                - payable(b)
                == candidate["credit"]
            )
            signature = tuple(r[:6] for r in physical)
            if signature in seen:
                continue
            seen.add(signature)
            assert (
                replay(
                    env,
                    candidate["seed"],
                    fixture(tape, h, b, c),
                    tape,
                    effects,
                    [0] * 40,
                    rules,
                )
                == 10
            )
            if candidate["world"] == "actual":
                original = sources[candidate["seed"]]
                measured = real_replay(
                    original, candidate["lock"] - 1, path, rules, env
                )
                assert all(
                    (s["effect"], s["board"], s["hold"])
                    == (p["effect"], p["board"], p["hold"])
                    for s, p in zip(effects, measured, strict=True)
                )
            for *effect, keys in physical:
                key = tuple(effect)
                past = inventory.get(key)
                if past is None or (len(keys), keys) < (len(past), past):
                    inventory[key] = keys
            routes.append(dict(**candidate, anchor=row["mask"]))
            if len(seen) == MAX_ROUTES_PER_ANCHOR:
                break
    result = dict(
        census=digest(receipt),
        seeds=sorted(sources),
        anchors=sorted(r["mask"] for r in rank),
        witnesses=routes,
        records=[(*edge, keys) for edge, keys in sorted(inventory.items())],
    )
    verified = replay_normalized_effects(result, rules)
    assert "tensorflow" not in sys.modules
    save(catalog, result)
    print(
        "discovery totals",
        dict(stats),
        "accepted",
        len(rank),
        len(routes),
        dict(verified),
        flush=True,
    )


def audit(catalog, measurement, output):
    data, measured, source = map(load, (catalog, measurement, SOURCE))
    assert digest(catalog) == measured["inputs"][catalog.name]
    assert digest(SOURCE) == measured["inputs"][SOURCE.name]
    base, _ = closed2649()
    graph = Graft(data)
    graph.apply(base)
    assert min(edge[0][0] for edge in graph.new) == 4
    assert len(graph.new) == measured["new_effects"]
    counts = Counter(edge[0][0] for edge in graph.new)
    anchors = set(data["anchors"])
    rules, env = shapes_and_kicks(), core()
    results = []
    for (game, i, raw, ctx, _), row in zip(
        cases(source), measured["rows"], strict=True
    ):
        assert (game["seed"], i + 1) == (row["seed"], row["lock"])
        findings = {}
        for arm, proof in row["bounded"].items():
            steps = proof["keys"]
            checked = real_replay(game, i, steps, rules, env)
            assert [m["effect"] for m in proof["moves"] if m["admitted"]] == [
                e["effect"] for e in checked
            ]
            assert not any(e["break_bank"] for e in checked)
            findings[arm] = dict(
                locks=len(steps),
                **used_edges(steps, raw, ctx, graph.new, anchors, rules),
            )
        results.append(dict(seed=row["seed"], lock=row["lock"], arms=findings))
    assert "tensorflow" not in sys.modules
    save(
        output,
        dict(
            catalog=digest(catalog),
            measurement=digest(measurement),
            effects_by_depth=counts,
            paths=results,
        ),
    )


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for name, args in (
        ("discover", ("library", "tables", "cache", "receipt", "catalog")),
        ("evaluate", ("receipt", "catalog", "cache", "output")),
        ("audit", ("catalog", "measurement", "output")),
    ):
        run = sub.add_parser(name)
        for arg in args:
            run.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.phase == "discover":
        if args.receipt.exists() or args.catalog.exists():
            p.error("Choose fresh discovery outputs")
        discover(args.library, args.tables, args.cache, args.receipt, args.catalog)
    else:
        if args.output.exists():
            p.error("Choose a fresh evaluation output")
        if args.phase == "evaluate":
            evaluate(args.receipt, args.catalog, args.cache, args.output)
        else:
            audit(args.catalog, args.measurement, args.output)


if __name__ == "__main__":
    main()
