"""Load the full burst graph through the diagnostic production controller."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from burst_depth4_anytime_pilot import (
    BURST,
    CATALOG,
    SOURCE,
    BurstDepth4Overlay,
    allocate,
    asset,
    cases,
    cpu_metadata,
    digest,
    plan_path,
)
from live_tsd_union import D, NINTH, P, PaidOverlay, exact_openings
from qtris.survival import live_pc10
from verify_burst_depth4_indexed import compile_indexed

from burst_public_value import overlay as paid_edges
from retro_bellman import PIECE_UNITS
from retro_cold import NativePublic, compare_exact
import retro_transforms
import retro_warm
from single_burst_public import single_edges
from visible_survival_audit import core
from chain_audit import shapes_and_kicks


MIXED = P / "global_burst_prefix01.json.gz"
SINGLES = P / "single_burst_full01.npz"


def append_nodes(book, extra):
    book.nodes += tuple(sorted(set(extra).difference(book.nodes)))
    book.choices.cache_clear()


def profiles_by_depth(book):
    children = [set() for _ in book.nodes]
    for (source, kind, _), arcs in book.edges.items():
        for (target, _, _), _ in arcs:
            assert book.nodes[target][0] == book.nodes[source][0] + 1
            children[source].add((target, PIECE_UNITS[kind]))
    profiles = [set() for _ in book.nodes]
    order = sorted(range(len(book.nodes)), key=lambda i: -book.nodes[i][0])
    for i in order:
        if book.done((i,)):
            profiles[i].add(0)
        else:
            for target, unit in children[i]:
                profiles[i].update(value + unit for value in profiles[target])
    return profiles


def preserved(book, previous_nodes, previous_edges):
    assert book.nodes[: len(previous_nodes)] == previous_nodes
    count = 0
    for branch, arcs in previous_edges.items():
        current = dict(book.edges[branch])
        for effect, keys in arcs:
            assert current[effect] == keys
            count += 1
    return count


class SinglesOnly(PaidOverlay):
    def __init__(self):
        self.seeds = set()

    def records(self):
        yield from (("four_single", r) for r in single_edges(SINGLES))


class FullBurstOverlay(BurstDepth4Overlay):
    def __init__(self):
        super().__init__()
        self.mixed = asset(MIXED)
        self.seeds.update(self.mixed["seeds"])

    def old_additions(self):
        yield from super().old_additions()
        yield from paid_edges(self.mixed)

    def records(self):
        yield from super().records()
        yield from (("mixed_burst", r) for r in paid_edges(self.mixed))

    def apply(self, book):
        original_nodes = tuple(book.nodes)
        original_edges = dict(book.edges)
        with patch.object(retro_transforms, "expand_nodes", append_nodes):
            super().apply(book)
            baseline_nodes = tuple(book.nodes)
            baseline_edges = dict(book.edges)
            singles = SinglesOnly()
            singles.apply(book)
        self.novel.update(singles.novel)
        self.added_nodes = len(book.nodes) - len(original_nodes)
        self.old_aliases = preserved(book, original_nodes, original_edges)
        self.burst_aliases = preserved(book, baseline_nodes, baseline_edges)
        self.before_singles_nodes = len(baseline_nodes)


def allocate_full(verify_cpu=False):
    overlay = FullBurstOverlay()
    with patch.object(retro_warm, "inventory_profiles", profiles_by_depth):
        cfg = allocate(overlay, verify_cpu=verify_cpu)
    return overlay, cfg


def check_opening_ids(ordinary, expanded):
    old, new = ordinary[1].book, expanded[1].book
    base, union = ordinary[3], expanded[3]
    total, echoes = exact_openings(base, union, old, new)
    assert base.entries == union.entries
    assert new.nodes[: len(old.nodes)] == old.nodes
    return total, echoes


def pilot(cache, output):
    indexed_file, provenance = compile_indexed(cache)
    source = json.loads(SOURCE.read_bytes())
    with cpu_metadata():
        ordinary = live_pc10._load_planner(D, "closed2649")
        overlay, expanded = allocate_full(verify_cpu=True)
    assert set(source["seeds"]).isdisjoint(overlay.seeds)
    opening = check_opening_ids(ordinary, expanded)
    factory, packed, library, openings = expanded
    indexed = retro_warm.load_library(indexed_file)
    options = {
        "closed": ordinary,
        "full_ordinary": expanded,
        "full_indexed": (factory, packed, indexed, openings),
    }
    selection = tuple(cases(source))
    assert len(selection) == 31 and sum(c[-1] == "first" for c in selection) == 16
    result = dict(
        inputs={
            path.name: digest(path)
            for path in (
                Path(__file__),
                NINTH,
                BURST,
                CATALOG,
                MIXED,
                SINGLES,
                SOURCE,
                Path(__file__).with_name("burst_depth4_anytime_pilot.py"),
            )
        },
        ordinary_sha256=digest(Path(library._name)),
        indexed_sha256=digest(indexed_file),
        indexed_files=provenance,
        packs=dict(
            closed=[len(ordinary[1].book.nodes), len(ordinary[1].actions)],
            full=[len(packed.book.nodes), len(packed.actions)],
        ),
        old_aliases=overlay.old_aliases,
        before_singles_nodes=overlay.before_singles_nodes,
        before_singles_aliases=overlay.burst_aliases,
        opening_checks=opening,
        new_edges=overlay.novel,
        missing=overlay.missing,
        parity=[],
        samples=[],
    )
    print(
        "packs",
        result["packs"],
        opening,
        "aliases",
        overlay.old_aliases,
        overlay.burst_aliases,
        flush=True,
    )
    rules, env = shapes_and_kicks(), core()
    with ExitStack() as stack:
        baseline = stack.enter_context(NativePublic(library, packed))
        candidate = stack.enter_context(NativePublic(indexed, packed))
        for game, i, _, context, scope in selection:
            act, prior = baseline.decide(
                packed.book.roots,
                *context,
                12,
                nodes=20_000_000,
                deadline=perf_counter() + 6,
            )
            new, tested = candidate.decide(
                packed.book.roots,
                *context,
                12,
                nodes=20_000_000,
                deadline=perf_counter() + 6,
            )
            compare_exact(tested, prior)
            assert new == act
            result["parity"].append(
                dict(
                    seed=game["seed"],
                    lock=i + 1,
                    scope=scope,
                    old=prior,
                    indexed=tested,
                )
            )
            print(
                "parity",
                game["seed"],
                i + 1,
                scope,
                prior["target_suffixes"],
                round(prior["milliseconds"], 1),
                round(tested["milliseconds"], 1),
                flush=True,
            )
    for k, (game, i, raw, context, scope) in enumerate(selection):
        arms = tuple(options)
        order = arms[k % len(arms) :] + arms[: k % len(arms)]
        sample = dict(seed=game["seed"], lock=i + 1, scope=scope, order=order, arms={})
        for name in order:
            sample["arms"][name] = plan_path(
                *options[name], game, i, raw, context, rules, env
            )
        result["samples"].append(sample)
        tmp = output.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(output)
        print(
            "path",
            sample["seed"],
            sample["lock"],
            scope,
            [
                (
                    a,
                    row["moves"][0]["admitted"],
                    round(row["moves"][0]["ms"], 2),
                    row["credit"],
                    row["completed"],
                )
                for a, row in sample["arms"].items()
            ],
            flush=True,
        )
    assert "tensorflow" not in sys.modules


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    pilot(args.cache, args.output)


if __name__ == "__main__":
    main()
