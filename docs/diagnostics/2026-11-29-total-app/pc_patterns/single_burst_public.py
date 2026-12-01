"""Compare bounded public continuations with and without the complete four-single graph."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from burst_depth4_public import graph_edges, host_prefix
from burst_public_value import first_entry, overlay
from retro_bellman_anytime import NativeAnytime
from retro_book import payable, revealed, score_lock
from single_burst_expand import FORMAT, decoded
from terminal_tsd_pc2_public import (
    Book,
    P,
    ROOT,
    PackedBook,
    atlas_book,
    board_key,
    closed2649,
    core,
    load_library,
    native_library,
    records,
    rows,
    shapes_and_kicks,
    variants,
)
from visible_survival_audit import real_replay


def read(path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b)), sha256(b).hexdigest()


def single_edges(path):
    with np.load(path) as doc:
        assert json.loads(doc["meta"].tobytes())["format"] == FORMAT
        for d in range(10):
            # Decode each geometry once even when several pieces reach it.
            boards = {
                int(m): board_key(rows(int(m))) for m in np.unique(doc[f"d{d}"][:, :2])
            }
            keys = {}
            for before, after, p, lines, base, word in doc[f"d{d}"].tolist():
                if word not in keys:
                    keys[word] = decoded(word)
                yield from variants(
                    (d, boards[before]),
                    (d + 1, boards[after]),
                    p,
                    lines,
                    base,
                    keys[word],
                )


def base_graph():
    closed, fingerprints = closed2649()
    ninth, fingerprints["ninth"] = read(P / "terminal_tsd_pc2_prefix_atlas01.json.gz")
    earlier, fingerprints["earlier_burst"] = read(
        P / "burst_discovery_overlay01.json.gz"
    )
    depth4, fingerprints["depth4"] = read(P / "burst_depth4_catalog197_01.json.gz")
    mixed, fingerprints["mixed_burst"] = read(P / "global_burst_prefix01.json.gz")
    edges = [*records(closed), *atlas_book(ninth), *overlay(earlier), *overlay(mixed)]
    hosts = {at[1] for edge in edges for at in edge[:2] if at[0] == 4}
    missing = [
        m for m in depth4["discovery"]["anchors"] if board_key(rows(m)) not in hosts
    ]
    edges.extend(graph_edges(host_prefix(depth4["prefix_records"], missing)))
    edges.extend(graph_edges(depth4["suffix_records"]))
    return edges, fingerprints


def prepare(edges):
    before = perf_counter()
    book = Book(edges)
    packed = PackedBook(book)
    record = dict(
        nodes=len(book.nodes),
        edges=len(packed.actions),
        profiles=len(packed.arrays[-1]),
        pack_seconds=perf_counter() - before,
    )
    book.edges.clear()
    print("packing", record, flush=True)
    return packed, record


def follow(planner, game, index, raw, ctx, target, cap, nodes, rules, env):
    shown, mask, held, bank, combo = ctx
    states = planner.book.roots
    expected = []
    keys = []
    decisions = []
    credit = 0
    status = "no_route"
    for i in range(10):
        assert tuple(shown) == tuple(raw[i : i + 6])
        start = perf_counter()
        action, row = planner.decide(
            states,
            shown,
            mask,
            held,
            bank,
            combo,
            target - credit,
            deadline=start + cap / 1000,
            nodes=nodes,
        )
        row["serialized_ms"] = (perf_counter() - start) * 1000
        decisions.append(row)
        if row["serialized_ms"] > 100:
            status = "deadline"
            break
        if action is None or not row.get("target_suffixes"):
            break
        assert action.consumed == 1
        new_bank, combo, attack = score_lock(bank, combo, action.lines, action.base)
        assert new_bank >= bank
        credit += attack + payable(new_bank) - payable(bank)
        keys.append(action.keys)
        expected.append((action.board, new_bank, combo, attack, action.held))
        states, held, bank = action.states, action.held, new_bank
        if i == 9:
            assert not action.board and credit >= target
            status = "goal"
        else:
            fresh = raw[i + 6]
            mask = revealed(mask, [fresh])
            shown = (*shown[1:], fresh)
    if keys:
        replay = real_replay(game, index, keys, rules, env)
        for got, exp in zip(replay, expected, strict=True):
            assert (
                board_key(got["board"]),
                got["effect"][0],
                got["effect"][1],
                got["effect"][3],
                got["hold"],
            ) == exp
            assert not got["break_bank"] and not got["effect"][4]
    return dict(status=status, credit=credit, keys=keys, decisions=decisions)


def main():
    p = ArgumentParser(description=__doc__)
    for item in ("graph", "source", "output"):
        p.add_argument(item, type=Path)
    p.add_argument("--ms", type=int, default=82)
    p.add_argument("--nodes", type=int, default=750000)
    p.add_argument("--targets", type=int, nargs="+", default=(13, 16))
    args = p.parse_args()
    if args.output.exists() or not 0 < args.ms <= 95:
        p.error("Use a fresh output and a planner budget below 100ms")
    payload = args.source.read_bytes()
    source = json.loads(payload)
    assert (
        sha256(payload).hexdigest()
        == "870111000bb32a4955fdde469464ecacc8545a65ee3cfb31f7fbbe66cff98b53"
    )
    native = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    library = load_library(native)
    edges, baseline_hashes = base_graph()
    before, old_size = prepare(edges)
    edges.extend(single_edges(args.graph))
    after, size = prepare(edges)
    del edges
    rules, env = shapes_and_kicks(), core()
    result = dict(
        source_sha256=sha256(payload).hexdigest(),
        graph_sha256=sha256(args.graph.read_bytes()).hexdigest(),
        baseline=baseline_hashes,
        native_sha256=sha256(native.read_bytes()).hexdigest(),
        ms=args.ms,
        nodes=args.nodes,
        targets=args.targets,
        packs=dict(control=old_size, extended=size),
        arms={},
    )
    with (
        NativeAnytime(library, before) as control,
        NativeAnytime(library, after) as extended,
    ):
        planners = dict(control=control, extended=extended)
        for arm in ("selected", "paired_fit"):
            games = result["arms"][arm] = []
            for j, game in enumerate(source[arm]):
                i, raw, ctx = first_entry(game)
                order = tuple(planners) if j % 2 == 0 else tuple(reversed(planners))
                routes = {}
                for bench in order:
                    routes[bench] = {
                        target: follow(
                            planners[bench],
                            game,
                            i,
                            raw,
                            ctx,
                            target,
                            args.ms,
                            args.nodes,
                            rules,
                            env,
                        )
                        for target in args.targets
                    }
                games.append(
                    dict(seed=game["seed"], lock=i + 1, order=order, routes=routes)
                )
                print(
                    arm,
                    game["seed"],
                    {k: [x["status"] for x in v.values()] for k, v in routes.items()},
                    flush=True,
                )
                tmp = args.output.with_suffix(".partial")
                tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                tmp.replace(args.output)


if __name__ == "__main__":
    main()
