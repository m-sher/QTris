"""Expand the PC10 graph with physical paths through translated and mirrored boards."""

import argparse
from collections import defaultdict
from gzip import compress, decompress
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_frontier import offline
from retro_book import LOCKS, layout_from_example
from retro_close import audit_edges, load_overlay, payload, scan
from retro_merge import MergedBook, checked_edge


def expand_nodes(book, extra):
    original = book.nodes
    book.nodes = tuple(sorted(set(original).union(extra)))
    ids = {node: i for i, node in enumerate(book.nodes)}
    remap = [ids[node] for node in original]
    book.roots = (ids[0, ()],)
    book.edges = {
        (remap[src], kind, hold): tuple(
            ((remap[target], lines, base), keys)
            for (target, lines, base), keys in groups
        )
        for (src, kind, hold), groups in book.edges.items()
    }
    book.choices.cache_clear()


def viable(book, additional):
    children = [set() for _ in book.nodes]
    for (src, _, _), group in book.edges.items():
        children[src].update(target for (target, _, _), _ in group)
    for src, _, _, dst, _, _, _ in additional:
        children[src].add(dst)
    forward = set(book.roots)
    for src, destinations in enumerate(children):
        if src in forward:
            forward.update(destinations)
    backward = {book.nodes.index((LOCKS, ()))}
    for src in reversed(range(len(children))):
        if children[src] & backward:
            backward.add(src)
    return forward & backward


def capture_subsets(path):
    """Propose boards formed by reordered tiles from completed discovery games."""
    layouts = set()
    records = path.read_text().splitlines()
    for row in map(json.loads, records[1:]):
        for route in row["productive_routes"]:
            layout = layout_from_example({"raw": row["raw"], "witness": route}, False)
            layouts.add(tuple(sorted(tile.occupied for tile in layout.tiles)))
    boards = set()
    for shapes in layouts:
        filled = [0] * (1 << LOCKS)
        for subset in range(1, len(filled)):
            bit = subset & -subset
            bits = filled[subset ^ bit] | shapes[bit.bit_length() - 1]
            filled[subset] = bits
            rows = [(bits >> shift) & 1023 for shift in range(0, 40, 10)]
            rows = [r for r in rows if r != 1023]
            while rows and not rows[-1]:
                rows.pop()
            if 0 in rows:
                continue
            board = tuple(reversed(rows))
            boards.add((subset.bit_count(), board))
            boards.add(
                (subset.bit_count(), tuple(int(f"{r:010b}"[::-1], 2) for r in board))
            )
    return boards, len(layouts)


def generate(book, offsets, check, capture):
    old = set(book.nodes)
    expanded = set(old)
    layouts = 0
    if capture is not None:
        proposed, layouts = capture_subsets(capture)
        expanded.update(proposed)
    for offset in offsets:
        shift = [((i << offset) | (i >> (10 - offset))) & 1023 for i in range(1024)]
        for lut in (shift, [int(f"{x:010b}"[::-1], 2) for x in shift]):
            expanded.update((d, tuple(lut[x] for x in b)) for d, b in old)
    expand_nodes(book, expanded - old)
    engine_type, _ = offline().native_modules()
    edges, strata = scan(book, engine_type(max_holes=50), 0, 0, 24)
    if any(row["existing_not_reproduced"] for row in strata):
        raise RuntimeError("The native scan failed to reproduce a known edge")
    connected = viable(book, edges)
    extra = sorted(book.nodes[i] for i in connected if book.nodes[i] not in old)
    ids = {node: i for i, node in enumerate(sorted(old.union(extra)))}
    remap = {i: ids[book.nodes[i]] for i in connected}
    retained = [e for e in edges if e[0] in connected and e[3] in connected]
    verified = audit_edges(book, retained, 91173, check)
    return dict(
        offsets=offsets,
        captured_layouts=layouts,
        proposed=len(expanded - old),
        extra=extra,
        checked=verified,
        scanned_edges=len(edges),
        strata=strata,
        edges=[
            (remap[src], kind, hold, remap[dst], n, base, keys)
            for src, kind, hold, dst, n, base, keys in retained
        ],
    )


def load_transforms(book, path, book_hash, closure_hash):
    data = json.loads(decompress(path.read_bytes()))
    if (data["format"], data["book_sha256"], data["closure_sha256"]) != (
        "qtris-native-board-transform-v1",
        book_hash,
        closure_hash,
    ):
        raise ValueError("Physical board transforms require matching input graphs")
    expand_nodes(book, [(d, tuple(b)) for d, b in data["extra"]])
    groups = defaultdict(dict)
    for src, kind, hold, dst, n, base, keys in data["edges"]:
        _, _, _, _, keys = checked_edge(
            (dst, kind, hold, n, base, keys), book.nodes[src], book.nodes[dst]
        )
        group = groups[src, kind, hold]
        effect = dst, n, base
        if effect in group:
            raise ValueError("Repeated transformed edge")
        group[effect] = keys
    for branch, additions in groups.items():
        group = dict(book.edges.get(branch, ()))
        if group.keys() & additions.keys():
            raise ValueError("Transformed edge duplicates original graph")
        group.update(additions)
        book.edges[branch] = tuple(sorted(group.items()))
    return len(data["extra"]), len(data["edges"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "closure", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--offsets", nargs="+", type=int, default=None, choices=range(10)
    )
    parser.add_argument("--check", type=int, default=32)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    source, digest = payload(args.book)
    book = MergedBook(source)
    load_overlay(book, args.closure, digest)
    started = perf_counter()
    if args.capture is not None:
        if (
            sha256(args.capture.read_bytes()).hexdigest()
            != source["capture"]["source_sha256"]
        ):
            raise ValueError("Capture and graph discovery sources disagree")
    offsets = (
        args.offsets if args.offsets is not None else ([] if args.capture else [0, 5])
    )
    result = generate(book, offsets, args.check, args.capture)
    result.update(
        format="qtris-native-board-transform-v1",
        book_sha256=digest,
        closure_sha256=sha256(args.closure.read_bytes()).hexdigest(),
        seconds=perf_counter() - started,
    )
    with args.output.open("xb") as f:
        f.write(compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))
    print(
        {
            k: len(v) if k in {"extra", "edges"} else v
            for k, v in result.items()
            if k != "strata"
        }
    )


if __name__ == "__main__":
    main()
