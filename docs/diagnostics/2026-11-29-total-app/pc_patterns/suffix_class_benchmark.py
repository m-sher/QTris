"""Check equivalence of known-supply continuations and benchmark public root queries."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import ctypes
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from burst_depth4_public import empty_contexts, graph_edges, host_prefix
from burst_public_value import overlay
from terminal_tsd_pc2_public import (
    Book,
    NativePublic,
    P,
    PackedBook,
    atlas_book,
    board_key,
    closed2649,
    load_library,
    masks,
    records,
    rows,
)


def packed_graph():
    catalog = json.loads(
        gzip.decompress((P / "burst_depth4_catalog197_01.json.gz").read_bytes())
    )
    ninth = json.loads(
        gzip.decompress((P / "terminal_tsd_pc2_prefix_atlas01.json.gz").read_bytes())
    )
    burst = json.loads(
        gzip.decompress((P / "burst_discovery_overlay01.json.gz").read_bytes())
    )
    closed, _ = closed2649()
    old = [*records(closed), *atlas_book(ninth), *overlay(burst)]
    old_nodes = {n for edge in old for n in edge[:2]}
    missing = [
        m
        for m in catalog["discovery"]["anchors"]
        if (4, board_key(rows(m))) not in old_nodes
    ]
    added = [
        *graph_edges(host_prefix(catalog["prefix_records"], missing)),
        *graph_edges(catalog["suffix_records"]),
    ]
    book = Book([*old, *added])
    return PackedBook(book)


def positions(data, book):
    idx = {n: i for i, n in enumerate(book.nodes)}
    for g in data["selected"]:
        trace = g["trajectory"]
        stream = tuple(masks(trace))
        ps = g["trajectory"][0]["pieces_before"]
        yield "cold", book.roots[0], tuple((ps[0], *ps[2:])), stream[0], 0, -1, -1
        entries = list(empty_contexts(g))
        for start, _, ctx in (entries[0], entries[-1]):
            yield "warm", book.roots[0], *ctx
            for d in range(1, 10):
                e = trace[start + d]
                prev = trace[start + d - 1]
                node = idx.get((d, board_key(prev["board"])))
                if node is None:
                    continue
                a, h, *pv = e["pieces_before"]
                yield (
                    "follow",
                    node,
                    (a, *pv),
                    stream[start + d],
                    h,
                    *prev["effect"][:2],
                )


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("source", "original", "variant", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    pack = packed_graph()
    assert len(pack.book.nodes) == 218965
    data = json.loads(args.source.read_bytes())
    libs = {a: load_library(getattr(args, a)) for a in ("original", "variant")}
    out = dict(
        hashes={
            k: sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("original", "variant", "source")
        },
        depth_counts=Counter(n[0] for n in pack.book.nodes),
        rows=[],
    )
    fields = (
        "total_future_suffixes",
        "target_suffixes",
        "completed_suffixes",
        "successful_credit",
        "attempted_credit",
        "attempted_locks",
        "keys",
    )
    with ExitStack() as stack:
        solvers = {
            a: stack.enter_context(NativePublic(lib, pack)) for a, lib in libs.items()
        }
        if hasattr(libs["variant"], "suffix_value_counts"):
            count = libs["variant"].suffix_value_counts
            arr = (ctypes.c_int64 * 11)()
            count.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]
            count.restype = None
            count(solvers["variant"].handle, arr)
            out["classes"] = list(arr)
        for j, (kind, node, preview, mask, h, bank, combo) in enumerate(
            positions(data, pack.book)
        ):
            for target in (0, 12):
                results = {}
                vals = {}
                for a in (
                    ("variant", "original")
                    if (j + bool(target)) % 2
                    else ("original", "variant")
                ):
                    action, r = solvers[a].decide(
                        (node,),
                        preview,
                        mask,
                        h,
                        bank,
                        combo,
                        target,
                        nodes=30_000_000,
                        deadline=perf_counter() + 6,
                    )
                    assert not r["stopped"]
                    vals[a] = [r[k] for k in fields]
                    if action:
                        vals[a].extend(
                            (action.board, action.held, action.lines, action.base)
                        )
                    results[a] = {
                        k: r[k]
                        for k in (
                            "milliseconds",
                            "actions",
                            "computed",
                            "cache_hits",
                            "visited",
                        )
                    }
                assert vals["original"] == vals["variant"], (
                    j,
                    kind,
                    node,
                    target,
                    vals,
                )
                out["rows"].append(
                    dict(
                        kind=kind,
                        node=node,
                        target=target,
                        evidence=vals["original"],
                        work=results,
                    )
                )
        print(out["depth_counts"], out.get("classes"), len(out["rows"]), flush=True)
    with args.output.open("x") as f:
        json.dump(out, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
