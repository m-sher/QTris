"""Evaluate the development-only earlier-double overlay on disjoint public empty entries."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

from terminal_tsd_pc2_public import Book, NativePublic, P, PackedBook, ROOT, atlas_book
from terminal_tsd_pc2_public import (
    board_key,
    closed2649,
    core,
    load_library,
    native_library,
)
from terminal_tsd_pc2_public import records, rows, shapes_and_kicks, study, variants


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("prefix", "discovery", "source", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--retry", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose fresh output")
    ninth = json.loads(gzip.decompress(args.prefix.read_bytes()))
    added = json.loads(gzip.decompress(args.discovery.read_bytes()))
    src = json.loads(args.source.read_bytes())
    assert not set(added["seeds"]) & set(src["seeds"])
    closed, fingerprints = closed2649()
    combined = [*records(closed), *atlas_book(ninth)]
    for d, b, a, p, n, base, keys in added["records"]:
        combined.extend(
            variants(
                (d, board_key(rows(b))),
                (d + 1, board_key(rows(a))),
                p,
                n,
                base,
                tuple(keys),
            )
        )
    book = Book(combined)
    native = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    result = dict(
        hashes={
            k: sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("prefix", "discovery", "source")
        },
        closed=fingerprints,
        native=sha256(native.read_bytes()).hexdigest(),
        nodes=len(book.nodes),
        arms={},
    )
    rules, env = shapes_and_kicks(), core()
    with NativePublic(load_library(native), PackedBook(book)) as planner:
        if args.retry:
            prior = json.loads(args.retry.read_bytes())
            assert all(prior[k] == v for k, v in result.items() if k != "arms")
            for arm, games in prior["arms"].items():
                for source, game in zip(src[arm], games, strict=True):
                    assert source["seed"] == game["seed"]
                    capped = {
                        r["lock"]: r
                        for r in game["roots"]
                        if r["extended"]["root"]["stopped"]
                    }
                    if not capped:
                        continue
                    revised = study(
                        source, {"extended": planner}, rules, env, retry_locks=capped
                    )
                    for row in revised["roots"]:
                        old = capped[row["lock"]]
                        old["extended_first_pass"] = old["extended"]
                        old["extended"] = row["extended"]
                        assert not old["extended"]["root"]["stopped"]
            args.output.write_text(json.dumps(prior, separators=(",", ":")) + "\n")
            return
        for arm in ("selected", "paired_fit"):
            games = result["arms"][arm] = []
            for g in src[arm]:
                row = study(g, {"extended": planner}, rules, env)
                games.append(row)
                tmp = args.output.with_suffix(".partial")
                tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                tmp.replace(args.output)
                print(
                    arm,
                    g["seed"],
                    len(row["roots"]),
                    sum(
                        r["extended"]["continuation"]["status"] == "goal"
                        for r in row["roots"]
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
