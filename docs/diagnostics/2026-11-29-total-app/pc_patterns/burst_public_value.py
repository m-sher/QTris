"""Compare public chances of returning empty with higher credit at natural entries."""

from argparse import ArgumentParser
from contextlib import ExitStack
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, seed_draws
from terminal_tsd_pc2_public import (
    Book,
    NativePublic,
    P,
    ROOT,
    PackedBook,
    atlas_book,
    board_key,
    closed2649,
    core,
    load_library,
    masks,
    native_library,
    public_path,
    query,
    records,
    rows,
    shapes_and_kicks,
    variants,
)


def overlay(blob):
    for d, b, a, piece, lines, base, keys in blob["records"]:
        yield from variants(
            (d, board_key(rows(b))),
            (d + 1, board_key(rows(a))),
            piece,
            lines,
            base,
            tuple(keys),
        )


def first_entry(game):
    trace = game["trajectory"]
    tape = tuple(PIECES.index(x) for x in seed_draws(game["seed"], len(trace) + 15))
    cursor = 0
    for i, (e, mask) in enumerate(zip(trace, masks(trace), strict=True)):
        raw = tape[cursor : cursor + 16]
        hand = e["pieces_before"][1]
        assert e["pieces_before"] == [raw[0], hand, *raw[1:6]]
        cursor += 1 + int(e["keys"][0] == 1 and not hand)
        if not i or not hand or i + 10 > len(trace):
            continue
        bank, combo = trace[i - 1]["effect"][:2]
        if bank >= 4 and not any(trace[i - 1]["board"]):
            return i, raw, (raw[:6], mask, hand, bank, combo)
    raise ValueError("Missing mature empty entry")


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("ninth", "burst", "source", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    baseline, proof = closed2649()
    bonus = json.loads(decompress(args.burst.read_bytes()))
    src = json.loads(args.source.read_bytes())
    arms = ("selected", "paired_fit")
    seeds = {g["seed"] for arm in arms for g in src[arm]}
    assert seeds == set(src["seeds"]) and seeds.isdisjoint(bonus["seeds"])
    old = [
        *records(baseline),
        *atlas_book(json.loads(decompress(args.ninth.read_bytes()))),
    ]
    books = {"ninth": Book(old), "burst": Book([*old, *overlay(bonus)])}
    so = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    lib = load_library(so)
    report = dict(
        inputs={
            k: sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("ninth", "burst", "source")
        },
        closed=proof,
        arms={},
    )
    rules, env = shapes_and_kicks(), core()
    with ExitStack() as stack:
        planners = {
            k: stack.enter_context(NativePublic(lib, PackedBook(b)))
            for k, b in books.items()
        }
        for arm in arms:
            games = report["arms"][arm] = []
            for g in src[arm]:
                i, raw, ctx = first_entry(g)
                outcomes = {}
                for name, p in planners.items():
                    row = outcomes[name] = {}
                    for target in (14, 16, 18):
                        act, ev = query(
                            p, p.book.roots, *ctx, target, ms=3000, nodes=10000000
                        )
                        assert not ev["stopped"]
                        route = public_path(
                            g, i, raw, ctx, p, act, ev, rules, env, credit_target=target
                        )
                        row[target] = dict(
                            targets=ev["target_suffixes"],
                            total=ev["total_future_suffixes"],
                            continuation=route,
                        )
                games.append(dict(seed=g["seed"], lock=i + 1, results=outcomes))
                print(arm, g["seed"], i + 1, flush=True)
    with args.output.open("x") as f:
        json.dump(report, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
