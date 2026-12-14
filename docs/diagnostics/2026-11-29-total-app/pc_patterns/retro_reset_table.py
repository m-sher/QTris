"""Compile the exact causal completion-first policy for all public reset previews."""

import argparse
from gzip import compress
from hashlib import sha256
from itertools import permutations
import json
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter

from retro_book import revealed
from retro_close import load_overlay, payload
from retro_cold import NativePublic
from retro_merge import MergedBook
from retro_warm import PackedBook, load_library


def initialize(packed, path, cache_bits):
    global planner
    planner = NativePublic(load_library(path), packed, cache_bits)
    Finalize(planner, planner.close, exitpriority=1)


def solve_group(group):
    results = {}
    for queue in group:
        action, info = planner.decide(
            planner.book.roots,
            queue,
            revealed(0, queue),
            0,
            -1,
            -1,
            0,
            deadline=perf_counter() + 15,
            nodes=10_000_000,
        )
        if info["stopped"] or info["total_future_suffixes"] != 840:
            raise RuntimeError(f"Unresolved opening {queue}: {info}")
        done = info["completed_suffixes"]
        entry = None
        if action is not None:
            if not done or info["target_suffixes"] != done:
                raise RuntimeError("Invalid completion count at reset")
            credit = round(info["conditional_credit"] * done)
            entry = [
                action.states[0],
                action.lines,
                action.base,
                action.keys[0] == 1,
                action.keys,
                done,
                info["total_future_suffixes"],
                credit,
            ]
        elif done:
            raise RuntimeError("Exact root abstained with a reachable completion")
        results["".join(map(str, queue))] = entry
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "closure", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-bits", type=int, default=20)
    parser.add_argument("--transforms", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new table filename")
    data, digest = payload(args.book)
    book = MergedBook(data)
    load_overlay(book, args.closure, digest)
    closure_sha = sha256(args.closure.read_bytes()).hexdigest()
    if args.transforms:
        from retro_transforms import load_transforms

        load_transforms(book, args.transforms, digest, closure_sha)
    packed = PackedBook(book)
    words = list(permutations(range(1, 8), 6))
    groups = [words[i : i + 24] for i in range(0, len(words), 24)]
    entries = {}
    started = perf_counter()
    with get_context("fork").Pool(
        args.workers,
        initializer=initialize,
        initargs=(packed, args.library, args.cache_bits),
    ) as pool:
        for i, group in enumerate(pool.imap_unordered(solve_group, groups)):
            entries.update(group)
            if i % 20 == 0:
                print(len(entries), len(words), perf_counter() - started, flush=True)
    if len(entries) != len(words):
        raise RuntimeError("Opening table has missing public observations")
    records = dict(
        format="qtris-public-reset-table-v1",
        book_sha256=digest,
        closure_sha256=closure_sha,
        native_sha256=sha256(args.library.read_bytes()).hexdigest(),
        target=0,
        entries=entries,
    )
    if args.transforms:
        records["transforms_sha256"] = sha256(args.transforms.read_bytes()).hexdigest()
    with args.output.open("xb") as f:
        f.write(
            compress(
                json.dumps(records, sort_keys=True, separators=(",", ":")).encode(),
                mtime=0,
            )
        )
    print(
        "complete",
        len(entries),
        sum(v is not None for v in entries.values()),
        flush=True,
    )


if __name__ == "__main__":
    main()
