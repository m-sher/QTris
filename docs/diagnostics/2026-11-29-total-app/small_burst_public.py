"""Measure a small late burst overlay on disjoint natural public roots."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter

from burst_depth4_anytime_pilot import (
    D,
    P,
    BurstDepth4Overlay,
    allocate,
    asset,
    cases,
    cpu_metadata,
    digest,
    plan_path,
)
from live_tsd_union import exact_openings

from burst_depth4_public import graph_edges
from chain_audit import score, shapes_and_kicks
from public_pressure_verify import move_board
from retro_cold import NativePublic
from retro_merge import board_key
from visible_survival_audit import core

OVERLAY = P / "small_burst_overlay01.json.gz"
SOURCES = {
    "default": D / "live_finish_polish512_08.json.gz",
    "closed": D / "live_tsd_union512_08.json.gz",
}
ARMS = ("wildcard", "small_burst")


class SmallBurstOverlay(BurstDepth4Overlay):
    def __init__(self, path):
        super().__init__()
        self.small = asset(path)

    def records(self):
        yield from super().records()
        yield from (("small_burst", e) for e in graph_edges(self.small["records"]))


def cohort():
    selected, seeds = [], set()
    for key, path in SOURCES.items():
        data = asset(path)
        games = data[key]
        assert len(games) == 8 and {g["seed"] for g in games} == set(data["seeds"])
        assert not seeds & set(data["seeds"])
        assert all(not g["censored"] and g["locks"] == 512 for g in games)
        seeds.update(data["seeds"])
        selected.extend(games)
    return dict(selected=selected), seeds


def new_path_edges(run, raw, hold, parent, index, rules):
    board = [0] * 40
    result = []
    for d, keys in enumerate(run["keys"]):
        active = raw[d]
        swap = keys[0] == 1
        piece = hold if swap else active
        before = d, board_key(board)
        used = [k for k in keys if k != 11]
        board, lines, spin, _ = move_board(board, active, piece, used, rules)
        _, base, _ = score(lines, spin, bool(lines and not any(board)), 4, -1)
        after = d + 1, board_key(board)
        arc = index.get(after), lines, base
        source = index.get(before), piece, swap
        old = arc in dict(parent.edges.get(source, ()))
        reason = run["moves"][d]["reason"]
        if not old and reason in ("pc_book_cold", "pc_book_warm", "pc_book_salvage"):
            result.append(
                dict(
                    depth=d,
                    before=before,
                    after=after,
                    piece=piece,
                    hold=swap,
                    lines=lines,
                    base=base,
                    keys=used,
                )
            )
        if swap:
            hold = active
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--overlay", default=OVERLAY, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    source, seeds = cohort()
    wildcard, addition = BurstDepth4Overlay(), SmallBurstOverlay(args.overlay)
    assert not seeds & wildcard.seeds
    with cpu_metadata():
        parent = allocate(wildcard, verify_cpu=True)
        expanded = allocate(addition, verify_cpu=True)
    assert len(parent[1].book.nodes) == 218965 and wildcard.missing == addition.missing
    opening_count = exact_openings(
        parent[3], expanded[3], parent[1].book, expanded[1].book
    )
    options = dict(zip(ARMS, (parent, expanded), strict=True))
    baseline = parent[1].book
    indices = {node: i for i, node in enumerate(baseline.nodes)}
    rules, env = shapes_and_kicks(), core()
    result = dict(
        inputs={
            x.name: digest(x) for x in (Path(__file__), *SOURCES.values(), args.overlay)
        },
        graph_nodes={a: len(config[1].book.nodes) for a, config in options.items()},
        additions={
            a: dict(g.novel) for a, g in zip(ARMS, (wildcard, addition), strict=True)
        },
        library=digest(Path(parent[2]._name)),
        openings=opening_count,
        samples=[],
    )
    scope_idx = Counter()
    with ExitStack() as stack:
        exact = {
            a: stack.enter_context(NativePublic(config[2], config[1]))
            for a, config in options.items()
        }
        for g, i, raw, context, scope in cases(source):
            order = ARMS if scope_idx[scope] % 2 == 0 else tuple(reversed(ARMS))
            scope_idx[scope] += 1
            row = dict(seed=g["seed"], lock=i + 1, scope=scope, order=order, arms={})
            for arm in order:
                run = plan_path(*options[arm], g, i, raw, context, rules, env)
                _, proof = exact[arm].decide(
                    options[arm][1].book.roots,
                    *context,
                    12,
                    deadline=perf_counter() + 3,
                    nodes=16_000_000,
                )
                run["unbounded_root"] = proof
                run["new_edges"] = new_path_edges(
                    run, raw, context[2], baseline, indices, rules
                )
                assert arm != "wildcard" or not run["new_edges"]
                row["arms"][arm] = run
            result["samples"].append(row)
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
            tmp.replace(args.output)
            print(
                g["seed"],
                i + 1,
                scope,
                [
                    (
                        a,
                        r["moves"][0]["admitted"],
                        round(r["moves"][0]["ms"], 2),
                        r["credit"],
                        len(r["new_edges"]),
                    )
                    for a, r in row["arms"].items()
                ],
                flush=True,
            )
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
