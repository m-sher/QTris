"""Rank unobserved wildcard197 anchors using static scoring and lawful inventories."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import log2
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from burst_depth4_anytime_pilot import (
    BURST,
    CATALOG,
    SOURCE,
    BurstDepth4Overlay,
    cases,
    plan_path,
)
from live_single_burst_union import check_opening_ids, profiles_by_depth
from live_tsd_union import D, NINTH, P, allocate, cpu_metadata, digest
from verify_burst_depth4_indexed import compile_indexed
from wild_h7_book_graft import Graft, full, load, replay_normalized_effects, save

from burst_depth4_catalog import check, clear_paths, geometry, no_clear_paths
from chain_audit import score, shapes_and_kicks
from combo_refill_play import fixture, replay
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_book import revealed
from retro_cold import NativePublic
from retro_merge import board_key
from revealed_survival_audit import offers
from terminal_burst_covers import CoverCounter
from terminal_tsd_pc2 import pack, rows, tiles
from terminal_tsd_pc2_atlas import stock
from terminal_tsd_pc2_public import closed2649, public_path
from tsd_discovery_overlay import reflect
from visible_survival_audit import core
import retro_warm


ATLAS = P / "terminal_clear_bursts01.json.gz"
REFERENCE = D / "burst_depth4_indexed31.json"
N_CLASSES = 16


def terminal_value(atlas):
    actions = {tuple(g["lines"]): g["actions"] for g in atlas["arcs"]}
    result = {}
    for seq in map(tuple, atlas["targets"]):
        remaining = {0: 0}
        for i in range(len(seq) - 1, -1, -1):
            bank = 4 + i
            vals = [
                score(seq[i], spin, i == len(seq) - 1, bank, i - 1)[0]
                for spin in range(4)
            ]
            layer = {}
            for before, _, after, spin, _ in actions[seq[i:]]:
                new_bank, _, sent = vals[spin]
                assert new_bank == bank + 1
                result_credit = sent + 1 + remaining[after]
                layer[before] = max(layer.get(before, 0), result_credit)
            remaining = layer
        result[seq] = remaining
    return result


def assembled(atlas, values):
    layers = defaultdict(dict)
    goals = set(values)
    for seq, boards in values.items():
        layer = layers[10 - len(seq)]
        for mask, credit in boards.items():
            if credit >= 12:
                layer[mask] = max(layer.get(mask, 0), credit)
    filtered = []
    for g in atlas["arcs"]:
        seq = tuple(g["lines"])
        eligible = g["actions"]
        if seq in goals:
            eligible = [s for s in eligible if values[seq][s[0]] >= 12]
        filtered.append(dict(lines=seq, actions=eligible))
    return layers, dict(arcs=filtered, targets=atlas["targets"])


def lookup(book):
    edges = [defaultdict(list) for _ in range(8)]
    for (source, piece, swap), actions in book.edges.items():
        depth, before = book.nodes[source]
        if depth > 7 or len(before) > 4:
            continue
        group = edges[depth][source]
        for (dest, n, base), keys in actions:
            if n or base or len(book.nodes[dest][1]) > 4:
                continue
            group.append((dest, piece, swap, keys))
    return edges


def legal_split(word):
    return any(
        len(set(word[:i])) == i and len(set(word[i:])) == len(word) - i
        for i in range(len(word) + 1)
    )


def direct_prefixes(roots, edges):
    current = {root: {(): ()} for root in roots}
    untyped = set(roots)
    for d in range(4):
        untyped = {end for source in untyped for end, *_ in edges[d].get(source, ())}
        nxt = defaultdict(dict)
        for before, prefixes in current.items():
            for after, p, hold, keys in edges[d].get(before, ()):
                if hold:
                    continue
                for seq, path in prefixes.items():
                    word = (*seq, p)
                    if legal_split(word):
                        nxt[after].setdefault(word, (*path, tuple(keys)))
        current = nxt
    return current, untyped


def baseline_terminals(anchor, masks, edges, terminals):
    front = {anchor}
    out = set()
    for d in range(4, 8):
        front = {t for b in front for t, *_ in edges[d].get(b, ())}
        if d + 1 in terminals:
            out.update(masks[k] for k in front if masks[k] in terminals[d + 1])
    return out


def compatible(mask, old, terminals, dense, covers):
    result = Counter()
    for d, targets in sorted(dense.items()):
        included = targets[(targets & np.uint64(mask)) == np.uint64(mask)]
        result["contained"] += len(included)
        for b in map(int, included):
            if not covers.count(mask ^ b):
                continue
            result["target12"] += 1
            value = terminals[d][b]
            result["target13"] += value >= 13
            if b not in old:
                result["outside12"] += 1
                result["outside13"] += value >= 13
    return result


def rank(c):
    return (
        -(c["outside12"] + c["outside13"]) * (1 + log2(c["inventories"])),
        -c["outside13"],
        -c["outside12"],
        -c["inventories"],
        c["mask"],
    )


def core_prefix(mask, seq, path, rules, env):
    for remaining in range(127):
        m = remaining
        for piece in seq:
            if piece not in offers(m):
                break
            m = revealed(m, [piece])
        else:
            break
    else:
        raise RuntimeError("No lawful bag phase for direct prefix")
    tape = list(seq)
    while len(tape) < 10:
        p = offers(m)[0]
        tape.append(p)
        m = revealed(m, [p])
    hold = 7
    board = [0] * 40
    steps = []
    for p, keys in zip(seq, path, strict=True):
        board, n, _, swap = move_board(board, p, hold, keys, rules)
        assert not n and not swap
        steps.append(dict(keys=keys, board=board, hold=hold, effect=[4, -1, 0, 0, 0]))
    assert pack(board) == mask and not any(board[:-4])
    assert replay(env, 8, fixture(tape, hold, 4, -1), tape, steps, [0] * 40, rules) == 4
    return dict(raw=seq, remaining=remaining, hold=hold, keys=path)


def choose(coverlib, out):
    atlas = load(ATLAS)
    terminals, _ = assembled(atlas, terminal_value(atlas))
    dense = {d: np.asarray(sorted(b), dtype=np.uint64) for d, b in terminals.items()}
    print(
        "payable terminal shapes",
        {
            d: (len(bs), sum(v >= 13 for v in bs.values()))
            for d, bs in terminals.items()
        },
        flush=True,
    )
    base, source = closed2649()
    overlay = BurstDepth4Overlay()
    overlay.apply(base)
    assert len(base.nodes) == 218965
    edges = lookup(base)
    typed, reachable = direct_prefixes(base.roots, edges)
    old = set(overlay.catalog["discovery"]["anchors"])
    board_masks = {
        i: pack(full(board))
        for i, (d, board) in enumerate(base.nodes)
        if 4 <= d <= 8 and len(board) <= 4
    }
    by_anchor = {board_masks[i]: i for i in typed}
    assert len(by_anchor) == len(typed) and all(a.bit_count() == 16 for a in by_anchor)
    assert all(reflect(a) in old for a in old)
    rules, env = shapes_and_kicks(), core()
    covers = CoverCounter(coverlib, tiles(rules[0]))
    universe = []
    for anchor, node in sorted(by_anchor.items()):
        if anchor in old:
            continue
        inventories = {stock(word) for word in typed[node]}
        old_reached = baseline_terminals(node, board_masks, edges, terminals)
        counts = compatible(anchor, old_reached, terminals, dense, covers)
        universe.append(
            dict(
                mask=anchor,
                inventories=len(inventories),
                words=len(typed[node]),
                old_terminals=len(old_reached),
                **{
                    name: counts[name]
                    for name in (
                        "contained",
                        "target12",
                        "target13",
                        "outside12",
                        "outside13",
                    )
                },
            )
        )
        if len(universe) % 1024 == 0:
            print("ranked anchors", len(universe), flush=True)
    heads = Counter(
        {
            "all_reachable": len(reachable),
            "direct_reachable": len(typed),
            "observed": len(old),
            "unobserved_direct": len(universe),
            "with_geometry12": sum(c["target12"] > 0 for c in universe),
            "with_geometry13": sum(c["target13"] > 0 for c in universe),
            "with_outside12": sum(c["outside12"] > 0 for c in universe),
            "with_outside13": sum(c["outside13"] > 0 for c in universe),
            "multiple_inventories": sum(c["inventories"] > 1 for c in universe),
        }
    )
    eligible = sorted((r for r in universe if r["outside12"]), key=rank)
    data = {r["mask"]: r for r in universe}
    classes, chosen = set(), []
    for record in eligible:
        mask = record["mask"]
        label = min(mask, reflect(mask))
        if label in classes:
            continue
        classes.add(label)
        for orient in sorted({label, reflect(label)} & data.keys()):
            word, path = min(typed[by_anchor[orient]].items())
            chosen.append(
                dict(**data[orient], prefix=core_prefix(orient, word, path, rules, env))
            )
        if len(classes) == N_CLASSES:
            break
    assert (
        chosen
        and len(chosen) <= N_CLASSES * 2
        and not set(c["mask"] for c in chosen) & old
    )
    summary = dict(
        sources={p.name: digest(p) for p in (ATLAS, BURST, CATALOG, NINTH, coverlib)},
        original_graph=source,
        seeds=sorted(overlay.seeds),
        counts=heads,
        universe=universe,
        chosen=chosen,
    )
    print("precompile census", dict(heads), flush=True)
    print(
        "selected",
        [
            tuple(
                c[k]
                for k in ("mask", "inventories", "target12", "outside12", "outside13")
            )
            for c in chosen
        ],
        flush=True,
    )
    save(out, summary)


def compile_catalog(census, out):
    summary = load(census)
    assert summary["sources"][ATLAS.name] == digest(ATLAS)
    anchors = {c["mask"] for c in summary["chosen"]}
    atlas = load(ATLAS)
    _, filtered = assembled(atlas, terminal_value(atlas))
    rules = shapes_and_kicks()
    layers, terminals, matches = geometry(filtered, anchors, rules)
    build, hits = no_clear_paths(layers, terminals, anchors)
    scoring = clear_paths(filtered, hits)
    check(build | scoring, rules)
    result = dict(
        census=digest(census),
        seeds=summary["seeds"],
        anchors=sorted(anchors),
        matches=matches,
        supported=len({b for d, b, *_ in build if d == 4}),
        terminals={d: len(hits[d]) for d in (6, 7, 8)},
        build=len(build),
        scoring=len(scoring),
        records=[
            (d, board_key(rows(b)), board_key(rows(a)), p, n, base, key)
            for d, b, a, p, n, base, key in sorted(build | scoring)
        ],
    )
    print("normalized", dict(replay_normalized_effects(result, rules)), flush=True)
    print(
        "compiled",
        {
            k: v
            for k, v in result.items()
            if k in ("build", "scoring", "supported", "terminals")
        },
        flush=True,
    )
    save(out, result)


def profiles_for(data, source, cache):
    old, new = BurstDepth4Overlay(), Graft(data)
    assert new.seeds.isdisjoint(source["seeds"])
    index, _ = compile_indexed(cache)
    lib = retro_warm.load_library(index)
    with (
        cpu_metadata(),
        patch.object(retro_warm, "inventory_profiles", profiles_by_depth),
    ):
        configs = {
            "wildcard": allocate(old, verify_cpu=True),
            "ranked": allocate(new, verify_cpu=True),
        }
    host = {node[1] for node in configs["wildcard"][1].book.nodes if node[0] == 4}
    assert {board_key(rows(m)) for m in data["anchors"]} <= host
    assert check_opening_ids(*configs.values()) == (5040, 5040)
    return configs, new, lib, index


def evaluate(census, catalog, cache, out):
    data, ranking, source, ref = map(load, (catalog, census, SOURCE, REFERENCE))
    assert data["census"] == digest(census) and data["seeds"] == ranking["seeds"]
    configs, new, lib, index = profiles_for(data, source, cache)
    assert digest(index) == ref["indexed_sha256"]
    env, rules = core(), shapes_and_kicks()
    proofs = dict(
        inputs={p.name: digest(p) for p in (census, catalog, SOURCE, REFERENCE, index)},
        nodes={name: len(cfg[1].book.nodes) for name, cfg in configs.items()},
        new_effects=len(new.new),
        old_aliases=new.untouched,
        first_edges=sum(e[0][0] == 4 for e in new.new),
        rows=[],
    )
    print({k: v for k, v in proofs.items() if k != "rows"}, flush=True)
    with (
        NativePublic(lib, configs["wildcard"][1]) as before,
        NativePublic(lib, configs["ranked"][1]) as after,
    ):
        for ordinal, ((game, i, tape, context, scope), expected) in enumerate(
            zip(cases(source), ref["rows"], strict=True)
        ):
            row = dict(seed=game["seed"], lock=i + 1, scope=scope, exact={}, bounded={})
            assert (row["seed"], row["lock"], scope) == (
                expected["seed"],
                expected["lock"],
                expected["scope"],
            )
            for target in (12, 13) if scope == "first" else (12,):
                pair = []
                for solver in (before, after):
                    _, saw = solver.decide(
                        solver.book.roots,
                        *context,
                        target,
                        deadline=perf_counter() + 6,
                        nodes=20_000_000,
                    )
                    assert saw["stopped"] is None
                    pair.append(saw)
                a, b = pair
                archived = expected["parity"][str(target)]
                assert (
                    list(a["keys"]) if a["keys"] else None,
                    a["target_suffixes"],
                    a["total_future_suffixes"],
                ) == (archived["keys"], archived["target"], archived["total"])
                assert (
                    a["total_future_suffixes"] == b["total_future_suffixes"]
                    and a["target_suffixes"] <= b["target_suffixes"]
                )
                row["exact"][target] = dict(zip(configs, pair, strict=True))
            order = tuple(configs) if ordinal % 2 == 0 else tuple(reversed(configs))
            for arm in order:
                f, packer, _, openers = configs[arm]
                row["bounded"][arm] = plan_path(
                    f, packer, lib, openers, game, i, tape, context, rules, env
                )
            proofs["rows"].append(row)
            print(
                row["seed"],
                i + 1,
                [x["target_suffixes"] for x in row["exact"][12].values()],
                [row["bounded"][a]["credit"] for a in configs],
                flush=True,
            )
    assert len(proofs["rows"]) == 31 and "tensorflow" not in sys.modules
    save(out, proofs)


def used_edges(steps, tape, context, graph, anchors, rules):
    hand, bank, combo = context[2:]
    before = [0] * 40
    anchor, novel = None, []
    for d, key in enumerate(steps):
        raw = tuple(lock_keys(key))
        active = tape[d]
        after, lines, spin, hold = move_board(before, active, hand, raw, rules)
        piece = hand if hold else active
        (bank, combo, _), base, _ = score(lines, spin, not any(after), bank, combo)
        if (
            (d, board_key(before)),
            (d + 1, board_key(after)),
            piece,
            lines,
            base,
            bool(hold),
        ) in graph:
            novel.append(d + 1)
        if d == 3 and not any(after[:-4]):
            p = pack(after)
            if p in anchors:
                anchor = p
        if hold:
            hand = active
        before = after
    return dict(anchor=anchor, new_locks=novel)


def diagnose(catalog, measurement, cache, out):
    data, source, prior = map(load, (catalog, SOURCE, measurement))
    assert prior["inputs"][catalog.name] == digest(catalog)
    configs, graft, lib, index = profiles_for(data, source, cache)
    assert digest(index) == prior["inputs"][index.name]
    env, rules = core(), shapes_and_kicks()
    results = dict(
        catalog=digest(catalog),
        measurement=digest(measurement),
        all_paths=[],
        targeted=[],
    )
    anchors = set(data["anchors"])
    with (
        NativePublic(lib, configs["wildcard"][1]) as old,
        NativePublic(lib, configs["ranked"][1]) as new,
    ):
        for (g, i, tape, ctx, _), old_row in zip(
            cases(source), prior["rows"], strict=True
        ):
            assert (g["seed"], i + 1) == (old_row["seed"], old_row["lock"])
            evidence = dict(seed=g["seed"], lock=i + 1, arms={})
            for name, saved in old_row["bounded"].items():
                evidence["arms"][name] = used_edges(
                    saved["keys"], tape, ctx, graft.new, anchors, rules
                )
            results["all_paths"].append(evidence)
            e = old_row["exact"]["12"]
            a, b = (old_row["bounded"][name] for name in configs)
            if (
                a["keys"] == b["keys"]
                and e["wildcard"]["target_suffixes"] == e["ranked"]["target_suffixes"]
            ):
                continue
            trial = dict(seed=g["seed"], lock=i + 1, exact={}, bounded=[])
            for arm, solver in (("wildcard", old), ("ranked", new)):
                action, info = solver.decide(
                    solver.book.roots,
                    *ctx,
                    12,
                    deadline=perf_counter() + 6,
                    nodes=20_000_000,
                )
                assert (
                    info["stopped"] is None
                    and info["target_suffixes"] == e[arm]["target_suffixes"]
                )
                path = public_path(
                    g, i, tape, ctx, solver, action, info, rules, env, credit_target=12
                )
                path.update(
                    used_edges(path["keys"], tape, ctx, graft.new, anchors, rules)
                )
                trial["exact"][arm] = path
            for order in (tuple(configs), tuple(reversed(configs))):
                repeated = {}
                for arm in order:
                    factory, packed, _, openings = configs[arm]
                    got = plan_path(
                        factory, packed, lib, openings, g, i, tape, ctx, rules, env
                    )
                    got.update(
                        used_edges(got["keys"], tape, ctx, graft.new, anchors, rules)
                    )
                    repeated[arm] = got
                trial["bounded"].append(repeated)
            results["targeted"].append(trial)
            print(
                trial["seed"],
                trial["lock"],
                [
                    (a, x["status"], x["credit"], x["new_locks"])
                    for a, x in trial["exact"].items()
                ],
                flush=True,
            )
    assert "tensorflow" not in sys.modules
    save(out, results)


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for stage, fields in (
        ("rank", ("coverlib", "output")),
        ("compile", ("census", "output")),
        ("evaluate", ("census", "catalog", "cache", "output")),
        ("diagnose", ("catalog", "measurement", "cache", "output")),
    ):
        command = sub.add_parser(stage)
        for field in fields:
            command.add_argument(field, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.phase == "rank":
        choose(args.coverlib, args.output)
    elif args.phase == "compile":
        compile_catalog(args.census, args.output)
    elif args.phase == "evaluate":
        evaluate(args.census, args.catalog, args.cache, args.output)
    else:
        diagnose(args.catalog, args.measurement, args.cache, args.output)


if __name__ == "__main__":
    main()
