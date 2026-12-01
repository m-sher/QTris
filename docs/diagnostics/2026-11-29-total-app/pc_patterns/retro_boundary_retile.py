"""Generate discovery-only local PC10 retiles and evaluate disjoint public roots."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from functools import cache
from gzip import compress, decompress
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import resource
from statistics import mean, median
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from anchor_tilings import TileSet, maximum_warm_credit
from retro_anytime_gauge import warm_roots
from retro_book import COMPLETE, FORMAT, compile_layout, layout_from_example
from retro_close import audit_edges, load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook, checked_edge
from retro_prefix_cover import load_prefix
from retro_tile_order import placements
from retro_transforms import expand_nodes, load_transforms
from retro_warm import PackedBook, load_library
from retro_reentry import load_rollout
from tsd_pc2 import REGION_ROWS


DEPTHS = (4, 5, 6)
LEFT = sum(1 << (10 * y) for y in range(4))
RIGHT = LEFT << 9
RECEIPT = "qtris-boundary-retile-v1"
MIRROR_KIND = (0, 1, 3, 2, 4, 7, 6, 5)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normalized(bits):
    rows = [bits >> (10 * y) & 1023 for y in range(3, -1, -1)]
    remaining = tuple(row for row in rows if row != 1023)
    return remaining[
        next((i for i, row in enumerate(remaining) if row), len(remaining)) :
    ]


def mirror_tile(tile):
    kind, bits = tile
    return MIRROR_KIND[kind], sum(
        1 << (10 * (i // 10) + 9 - i % 10) for i in range(40) if bits & (1 << i)
    )


def neighbors(bits):
    return (
        (bits & ~LEFT) >> 1
        | ((bits & ~RIGHT) << 1)
        | (bits >> 10)
        | ((bits << 10) & REGION_ROWS)
    )


def spans_group(group, touch):
    reached = {group[0]}
    while spare := (set(group) - reached):
        following = {p for p in spare if any(p in touch[q] for q in reached)}
        if not following:
            return False
        reached.update(following)
    return True


@cache
def covers(bits):
    if not bits:
        return ((),)
    first = (bits & -bits).bit_length() - 1
    return tuple(
        ((1 + (u.bit_length() - 1) // 4, mask), *tail)
        for mask, u in placements(4)[first]
        if mask & bits == mask
        for tail in covers(bits ^ mask)
    )


def inventory(tiles):
    counts = Counter(piece for piece, _ in tiles)
    return tuple(counts[i] for i in range(1, 8))


@cache
def warmed_inventories():
    shapes = set()
    for left in range(1, 8):
        second = min(7, 10 - left)
        third = 10 - left - second
        groups = [tuple(combinations(range(7), n)) for n in (left, second, third)]
        for bags in product(*groups):
            visible = Counter(p for group in bags for p in group)
            for hand in range(7):
                pool = visible.copy()
                pool[hand] += 1
                for spare in pool:
                    shapes.add(tuple(pool[i] - int(i == spare) for i in range(7)))
    return frozenset(shapes)


def potential_ports(ordered, group, replacement, old):
    columns = defaultdict(set)
    for depth in DEPTHS:
        originally_finished = sum(
            mask for i, (_, mask) in enumerate(ordered[:depth]) if i not in group
        )
        replaced = sum(i < depth for i in group)
        for head in combinations(replacement, replaced):
            bits = originally_finished + sum(mask for _, mask in head)
            board = normalized(bits)
            if board and (depth, board) not in old:
                columns[depth].add(board)
    return columns


def catalogue(capture, known):
    enc = capture.read_bytes()
    _, *rows = [json.loads(line) for line in enc.splitlines()]
    ordered = {}
    old_layouts = set()
    for row in rows:
        for witness in row["productive_routes"]:
            tiles = layout_from_example({"raw": row["raw"], "witness": witness}, False)
            order = tuple((tile.kind, tile.occupied) for tile in tiles.tiles)
            assert len(order) == 10 and sum(mask for _, mask in order) == REGION_ROWS
            old_layouts.add(tuple(sorted(order)))
            ordered.setdefault(order, set()).add(row["seed"])
    reports = {}
    stats = Counter(
        discovery_seeds=len(rows),
        captured_full_tilings=len(old_layouts),
        captured_orderings=len(ordered),
        captured_inventory_types=len({inventory(x) for x in old_layouts}),
    )
    known_layouts = old_layouts | {
        tuple(sorted(mirror_tile(tile) for tile in x)) for x in old_layouts
    }
    legal = warmed_inventories()
    for parent_index, (tiles, discovered) in enumerate(sorted(ordered.items())):
        touch = {
            i: {
                j
                for j, (_, next_tile) in enumerate(tiles)
                if j != i and neighbors(mask) & next_tile
            }
            for i, (_, mask) in enumerate(tiles)
        }
        terminal = tiles[-1]
        for size in (2, 3):
            for group in combinations(range(9), size):
                if group[0] >= 5 or group[-1] < 5 or not spans_group(group, touch):
                    continue
                stats[f"connected_{size}_groups"] += 1
                cells = sum(tiles[i][1] for i in group)
                same = tuple(sorted(tiles[i] for i in group))
                rest = tuple(t for i, t in enumerate(tiles) if i not in group)
                for alternative in covers(cells):
                    if tuple(sorted(alternative)) == same:
                        continue
                    assert len(alternative) == size
                    signature = tuple(sorted((*rest, *alternative)))
                    if signature in known_layouts:
                        stats["duplicates_of_capture"] += 1
                        continue
                    pool = inventory(signature)
                    if pool not in legal:
                        stats["outside_all_warm_bag_inventories"] += 1
                        continue
                    assert terminal in signature
                    entry = reports.setdefault(
                        signature,
                        {
                            "stock": pool,
                            "sizes": set(),
                            "ports": defaultdict(set),
                            "terminals": set(),
                            "parents": set(),
                            "seeds": set(),
                        },
                    )
                    for depth, ports in potential_ports(
                        tiles, group, alternative, known
                    ).items():
                        entry["ports"][depth].update(ports)
                    entry["sizes"].add(size)
                    entry["terminals"].add(terminal)
                    entry["parents"].add(parent_index)
                    entry["seeds"].update(discovered)
    stats.update(
        candidate_geometries=len(reports),
        candidate_inventories=len({e["stock"] for e in reports.values()}),
        candidates_with_novel_ports_both_sides=sum(
            bool(e["ports"][4] and e["ports"][6]) for e in reports.values()
        ),
    )
    return reports, stats, sorted({row["seed"] for row in rows})


def choose(report, limit):
    catalog = defaultdict(list)
    for tiles, attrs in report.items():
        catalog[attrs["stock"]].append((tiles, attrs))
    stocks = sorted(catalog, key=lambda stock: (len(catalog[stock]), stock))
    seen = defaultdict(set)
    selected = []
    counts = Counter()
    while stocks and len(selected) < limit:
        for group in stocks:
            options = catalog[group]

            def priority(option):
                tiles, attrs = option
                new = [attrs["ports"][d] - seen[d] for d in DEPTHS]
                sizes = attrs["sizes"]
                return (
                    bool(new[0] and new[2]),
                    sum(map(len, new)),
                    len(new[1]),
                    -min(counts[size] for size in sizes),
                    -sum(counts[("parent", p)] for p in attrs["parents"]),
                    tiles,
                )

            choice = max(range(len(options)), key=lambda i: priority(options[i]))
            tiles, attrs = options.pop(choice)
            for depth in DEPTHS:
                seen[depth].update(attrs["ports"][depth])
            counts.update(attrs["sizes"])
            counts.update(("parent", p) for p in attrs["parents"])
            selected.append((tiles, attrs))
            if len(selected) == limit:
                break
        stocks = [s for s in stocks if catalog[s]]
    return selected


class CachedRollout:
    """Reuse compiled action sets for identical boards and synthetic piece inputs."""

    FIELDS = ("moves", "keys", "boards", "effects")

    def __init__(self, engine, capacity):
        self.engine = engine
        self.capacity = capacity
        self.memo = OrderedDict()
        self.stats = Counter()

    def enumerate(self, boards, pieces, bank, combo):
        keys = [
            (tuple(b), tuple(q), a, c)
            for b, q, a, c in zip(boards, pieces, bank, combo, strict=True)
        ]
        distinct = list(dict.fromkeys(keys))
        missed = [x for x in distinct if x not in self.memo]
        self.stats.update(requests=len(keys), native_states=len(missed))
        just_created = {}
        if missed:
            native = self.engine.enumerate(*zip(*missed, strict=True))
            for i, key in enumerate(missed):
                s = slice(*native.offsets[i : i + 2])
                just_created[key] = tuple(
                    getattr(native, f)[s].copy() for f in self.FIELDS
                )
            self.stats["native_calls"] += 1
        rows = []
        for key in keys:
            if key in self.memo:
                self.memo.move_to_end(key)
                rows.append(self.memo[key])
            else:
                self.memo[key] = just_created[key]
                rows.append(just_created[key])
        while len(self.memo) > self.capacity:
            self.memo.popitem(last=False)
        result = {
            field: np.concatenate(data)
            for field, data in zip(self.FIELDS, zip(*rows, strict=True), strict=True)
        }
        return SimpleNamespace(
            offsets=np.r_[0, np.cumsum([len(row[0]) for row in rows])], **result
        )


def graph(args, depth5=False):
    source = args.book.read_bytes()
    book = MergedBook(json.loads(source))
    sha = sha256(source).hexdigest()
    closure = digest(args.closure)
    load_overlay(book, args.closure, sha)
    if depth5:
        load_prefix(book, args.prefix, sha, closure)
    return book


def generate(args):
    started = perf_counter()
    baseline = graph(args, True)
    slots, stats, seeds = catalogue(args.capture, set(baseline.nodes))
    assert set(seeds) == {
        int(s) for s in json.loads(args.book.read_bytes())["discovery_seeds"]
    }
    hashes = {
        k: digest(getattr(args, k)) for k in ("capture", "book", "closure", "prefix")
    }
    selected = choose(slots, len(slots) if args.compiled_target else args.limit)
    print("geometry", dict(stats), "compile", len(selected), flush=True)
    engine = CachedRollout(load_rollout(), args.cache)
    results = []
    attempted = 0
    if args.resume:
        previous = json.loads(decompress(args.resume.read_bytes()))
        assert previous["receipt"] == RECEIPT and previous["hashes"] == hashes
        attempted = previous["stats"]["selected_geometries"]
        assert attempted < len(selected)
        results = previous["layouts"]
        saved = [tuple(map(tuple, x["tiles"])) for x in results]
        available = {shape: i for i, (shape, _) in enumerate(selected[:attempted])}
        assert [available[shape] for shape in saved] == sorted(
            available[shape] for shape in saved
        )
        assert len(results) < args.compiled_target
        stats["no_native_complete_order"] = attempted - len(results)
        stats["compiled"] = len(results)
        stats["native_novel_both_sides"] = sum(
            {4, 6}.issubset(row["new_boundary_depths"]) for row in results
        )
        for row in results:
            stats[f"upper_credit_{row['maximum_warm_credit_ignoring_order']}"] += 1
    hold_anchors = sum(x["previous_terminal_tile_can_finish"] for x in results)
    known = set(baseline.nodes)
    for tiles, meta in selected[attempted:]:
        attempted += 1
        if attempted % 64 == 0:
            print("compile", attempted, "accepted", len(results), flush=True)
        compiled = compile_layout(engine, TileSet(tiles))
        if 0 not in compiled["edges"]:
            stats["no_native_complete_order"] += 1
            continue
        warm = maximum_warm_credit(compiled)
        possible_last = {
            tiles[(COMPLETE ^ mask).bit_length() - 1]
            for mask, edges in compiled["edges"].items()
            if any(edge[0] == COMPLETE for edge in edges)
        }
        anchor = bool(meta["terminals"].intersection(possible_last))
        added_depths = {
            key.bit_count()
            for key, board in compiled["boards"].items()
            if (key.bit_count(), board) not in known
        }
        hold_anchors += anchor
        stats["native_novel_both_sides"] += 4 in added_depths and 6 in added_depths
        stats[f"upper_credit_{warm}"] += 1
        stats["compiled"] += 1
        results.append(
            {
                "tiles": tiles,
                "source_seeds": sorted(meta["seeds"]),
                "group_sizes": sorted(meta["sizes"]),
                "inventory": meta["stock"],
                "previous_terminal_tile_can_finish": anchor,
                "new_boundary_depths": sorted(added_depths & set(DEPTHS)),
                "maximum_warm_credit_ignoring_order": warm,
                **compiled,
            }
        )
        if args.compiled_target and len(results) == args.compiled_target:
            break
    stats["native_terminal_anchor_can_finish"] = hold_anchors
    stats.update(
        selected_geometries=attempted,
        selected_inventories=len({meta["stock"] for _, meta in selected[:attempted]}),
        selected_sources=len(
            {seed for _, meta in selected[:attempted] for seed in meta["seeds"]}
        ),
    )
    artifact = {
        "format": FORMAT,
        "receipt": RECEIPT,
        "settings": {
            "limit": args.limit,
            "cache": args.cache,
            "compiled_target": args.compiled_target,
            "resume_sha256": digest(args.resume) if args.resume else None,
        },
        "hashes": hashes,
        "discovery_seeds": seeds,
        "stats": dict(stats),
        "cache_stats": dict(engine.stats),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "seconds": perf_counter() - started,
        "layouts": results,
    }
    args.output.write_bytes(
        compress(json.dumps(artifact, separators=(",", ":")).encode(), mtime=0)
    )
    print(
        "native",
        artifact["stats"],
        artifact["cache_stats"],
        artifact["seconds"],
        flush=True,
    )


def graft(book, layouts, *, capture=False):
    sub = MergedBook({"format": FORMAT, "layouts": layouts})
    existing = set(book.nodes)
    extra = set(sub.nodes) - existing
    expand_nodes(book, extra)
    ids = {n: i for i, n in enumerate(book.nodes)}
    counts = Counter()
    edges = []
    for (source, piece, hold), entry in sub.edges.items():
        src = ids[sub.nodes[source]]
        branch = src, piece, hold
        current = dict(book.edges.get(branch, ()))
        for (dest, lines, base), keys in entry:
            dst = ids[sub.nodes[dest]]
            ident = dst, lines, base
            if ident in current:
                continue
            _, _, _, _, keys = checked_edge(
                (dst, piece, hold, lines, base, keys), book.nodes[src], book.nodes[dst]
            )
            current[ident] = keys
            edges.append((src, piece, hold, dst, lines, base, keys))
            counts[book.nodes[src][0]] += 1
        book.edges[branch] = tuple(sorted(current.items()))
    verified = audit_edges(book, edges, 25163, len(edges))
    assert verified == len(edges)
    book.choices.cache_clear()
    receipt = {
        "new_nodes": len(extra),
        "new_nodes_by_depth": dict(Counter(d for d, _ in extra)),
        "verified_new_edges": verified,
        "new_edges_by_source_depth": dict(counts),
    }
    if capture:
        receipt["extra"] = sorted(extra)
        receipt["edges"] = edges
    return receipt


def query(book, library, roots, targets):
    results = []
    packed = PackedBook(book)
    for root in roots:
        visible, remaining, hold, bank, combo = root["public"]
        reports = {}
        for target in targets:
            with NativePublic(library, packed, 20) as solver:
                action, stats = solver.decide(
                    book.roots,
                    visible,
                    remaining,
                    hold,
                    bank,
                    combo,
                    target,
                    deadline=perf_counter() + 10,
                    nodes=20_000_000,
                )
            if stats["stopped"]:
                raise RuntimeError(
                    f"Exact query stopped at {root['seed']}/{target}: {stats['stopped']}"
                )
            reports[target] = {
                "worlds": stats["total_future_suffixes"],
                "complete": stats["completed_suffixes"],
                "targeted": stats["target_suffixes"],
                "credit": stats["successful_credit"],
                "milliseconds": stats["milliseconds"],
                "keys": list(action.keys) if action else None,
            }
        results.append(reports)
    return results


def compare(values, baseline, targets):
    summary = {}
    for t in targets:
        outcomes = {
            metric: [
                r[t][metric] - b[t][metric]
                for r, b in zip(values, baseline, strict=True)
            ]
            for metric in ("complete", "targeted", "credit")
        }
        assert all(x >= 0 for x in outcomes["targeted"])
        stats = {
            axis: {
                "increase": sum(v > 0 for v in changes),
                "tied": changes.count(0),
                "decrease": sum(v < 0 for v in changes),
                "delta": sum(changes),
                "mean_root_delta": mean(
                    v / r[t]["worlds"] for v, r in zip(changes, values, strict=True)
                ),
            }
            for axis, changes in outcomes.items()
        }
        stats.update(
            changed_first=sum(
                r[t]["keys"] != b[t]["keys"]
                for r, b in zip(values, baseline, strict=True)
            ),
            median_ms=median(r[t]["milliseconds"] for r in values),
            old={
                m: sum(r[t][m] for r in baseline)
                for m in ("worlds", "complete", "targeted", "credit")
            },
            new={
                m: sum(r[t][m] for r in values)
                for m in ("worlds", "complete", "targeted", "credit")
            },
        )
        assert stats["old"]["worlds"] == stats["new"]["worlds"]
        summary[t] = stats
    return summary


def evaluate(args):
    raw = json.loads(decompress(args.layouts.read_bytes()))
    assert raw["receipt"] == RECEIPT
    assert all(
        raw["hashes"][k] == digest(getattr(args, k))
        for k in ("book", "closure", "prefix")
    )
    archived = json.loads(args.roots.read_bytes())["expanded"]["roots"]
    roots = [
        {
            "seed": r["seed"],
            "lock": r["lock"],
            "public": r["public"],
            "panel": "archived",
        }
        for r in archived
    ]
    seeds = set(raw["discovery_seeds"])
    observed = {r["seed"] for r in roots}
    assert not observed & seeds
    for panel in args.fresh:
        report = json.loads(panel.read_bytes())
        assert not observed & set(report["seeds"]) and not seeds & set(report["seeds"])
        distinct = set()
        for row in warm_roots(panel, len(report["seeds"])):
            if row["seed"] in distinct:
                continue
            roots.append({**row, "panel": panel.stem})
            distinct.add(row["seed"])
        observed.update(distinct)
    library = load_library(args.library)
    result = {
        "hashes": {
            **{
                k: digest(getattr(args, k))
                for k in ("book", "closure", "prefix", "layouts", "roots", "library")
            },
            "fresh": {str(path): digest(path) for path in args.fresh},
        },
        "targets": args.target,
        "roots": roots,
        "arms": {},
    }
    if args.reordered:
        result["hashes"]["reordered"] = digest(args.reordered)
    arms = (
        ("original", "depth5", "reordered")
        if args.reordered
        else ("original", "depth5")
    )
    for label in arms:
        baseline = graph(args, label == "depth5")
        if label == "reordered":
            load_transforms(
                baseline,
                args.reordered,
                result["hashes"]["book"],
                result["hashes"]["closure"],
            )
        base = query(baseline, library, roots, args.target)
        if label == "depth5" and 12 in args.target:
            for a, b in zip(archived, base[: len(archived)], strict=True):
                recorded = a["curve"]["0"]
                assert (b[12]["targeted"], b[12]["complete"], b[12]["credit"]) == (
                    recorded["targeted"],
                    recorded["completed"],
                    recorded["successful_credit"],
                )
        additions = graft(baseline, raw["layouts"])
        above = query(baseline, library, roots, args.target)
        panels = {}
        for panel in sorted({r["panel"] for r in roots}):
            selected = [i for i, r in enumerate(roots) if r["panel"] == panel]
            panels[panel] = compare(
                [above[i] for i in selected],
                [base[i] for i in selected],
                args.target,
            )
        summary = compare(above, base, args.target)
        result["arms"][label] = {
            "base": base,
            "graft": above,
            "changes": additions,
            "summary": summary,
            "panels": panels,
        }
        args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        print(label, additions, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    create = phases.add_parser("generate")
    check = phases.add_parser("evaluate")
    for phase in (create, check):
        for key in ("book", "closure", "prefix"):
            phase.add_argument(key, type=Path)
        phase.add_argument("output", type=Path)
    create.add_argument("capture", type=Path)
    create.add_argument("--limit", type=int, default=128)
    create.add_argument("--cache", type=int, default=14000)
    create.add_argument("--compiled-target", type=int)
    create.add_argument("--resume", type=Path)
    check.add_argument("layouts", type=Path)
    check.add_argument("roots", type=Path)
    check.add_argument("library", type=Path)
    check.add_argument("--fresh", type=Path, action="append", default=[])
    check.add_argument("--reordered", type=Path)
    check.add_argument("--target", type=int, nargs="+", default=(0, 12, 14))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a fresh output")
    if args.phase == "generate" and min(args.limit, args.cache) <= 0:
        parser.error("Expected positive layout and cache limits")
    if args.phase == "generate" and (
        args.compiled_target is not None
        and args.compiled_target <= 0
        or args.resume
        and not args.compiled_target
    ):
        parser.error("Expected a positive compiled count when extending cached layouts")
    if args.phase == "generate":
        generate(args)
    else:
        evaluate(args)
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
