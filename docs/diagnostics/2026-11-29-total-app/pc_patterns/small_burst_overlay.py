"""Extend existing public setup routes into two difficult singles and a PC double."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from gzip import compress, decompress
from hashlib import sha256
import json
from pathlib import Path
import sys

from burst_depth4_public import graph_edges
from burst_public_value import overlay as discovery_edges
from chain_audit import score, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_burst_covers import CoverCounter, high_words, reflected, usable_stocks
from terminal_tsd_pc2 import pack, rows, tiles
from terminal_tsd_pc2_atlas import Family
from terminal_tsd_pc2_public import P, atlas_book, closed2649

ATLAS = P / "terminal_clear_bursts01.json.gz"
NINTH = P / "terminal_tsd_pc2_prefix_atlas01.json.gz"
DISCOVERY = P / "burst_discovery_overlay01.json.gz"
WILDCARD = P / "burst_depth4_catalog197_01.json.gz"
GOAL = (1, 1, 2)


def load(path):
    return json.loads(decompress(path.read_bytes()))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def host_boards():
    book, source = closed2649()
    hosts = {d: set() for d in (6, 7)}

    def record(node):
        d, word = node
        if d in hosts and len(word) <= 4 and sum(r.bit_count() for r in word) == 4 * d:
            hosts[d].add(pack((0,) * (4 - len(word)) + tuple(word)))

    for node in book.nodes:
        record(node)
    del book
    wildcard = load(WILDCARD)
    sets = (
        atlas_book(load(NINTH)),
        discovery_edges(load(DISCOVERY)),
        graph_edges(wildcard["suffix_records"]),
    )
    for group in sets:
        for before, after, *_ in group:
            record(before)
            record(after)
    return hosts, source


def census(atlas, cover):
    by_board = high_words(GOAL, atlas)
    native, tileable, typed = Counter(), Counter(), Counter()
    boards, compatible_words = set(), Counter()
    count_words, tested = Counter(), 0
    for mask, words in by_board.items():
        assert mask.bit_count() == 28 and set(words.values()) <= {12, 14, 16}
        threshold = max(words.values())
        native[threshold] += 1
        count_words.update(words.values())
        n = cover.count(mask)
        if not n:
            continue
        tileable[threshold] += 1
        inventory = cover.stocks(mask, n)
        if tested < 24:
            checked = cover.independent(mask)
            assert len(checked) == n and set(checked) == inventory
            tested += 1
        allowed = [v for word, v in words.items() if inventory & usable_stocks(7, word)]
        if allowed:
            boards.add(mask)
            typed[max(allowed)] += 1
            compatible_words.update(allowed)
    return boards, dict(
        native_max_value=native,
        tileable_max_value=tileable,
        compatible_max_value=typed,
        native_board_words=count_words,
        compatible_board_words=compatible_words,
        compatible_mirror_classes=len({reflected(m) for m in boards}),
        scalar_static_crosschecks=tested,
    )


def build_records(atlas, hosts, eligible, geometry, rules):
    roots = hosts[7] & eligible
    candidates = defaultdict(set)
    footprints = [(piece, mask) for piece, masks in geometry.items() for mask in masks]
    for target in eligible - roots:
        for piece, tile in footprints:
            if target & tile == tile and (prior := target ^ tile) in hosts[6]:
                candidates[prior, piece].add(target)
    family = Family({"routes": []}, rules)
    active, records = set(), {}

    def add(depth, b, a, piece, n, base, keys):
        signature = depth, b, a, piece, n, base
        keys = tuple(keys)
        prior = records.get(signature)
        if prior is None or (len(keys), keys) < (len(prior), prior):
            records[signature] = keys

    for (prior, piece), targets in sorted(candidates.items()):
        moves = family.build_moves(prior, piece)
        for after in targets & moves.keys():
            add(6, prior, after, piece, 0, 0, moves[after])
            active.add(after)
    statistics = dict(
        old_depth7_hosts=len(roots),
        candidate_depth6_host_types=len(candidates),
        candidate_static_depth7_targets=len(set().union(*candidates.values())),
        added_physical_depth7_hosts=len(active),
        added_setup_edges=len(records),
    )
    ready = roots | active
    for i, n in enumerate(GOAL):
        pending = set()
        for before, piece, after, spin, keys in atlas[GOAL[i:]]:
            if before not in ready:
                continue
            _, base, hard = score(n, spin, not after, 4, -1)
            assert hard and (not after) == (i == len(GOAL) - 1)
            add(7 + i, before, after, piece, n, base, keys)
            pending.add(after)
        ready = pending
    assert ready == {0}
    for (d, b, a, p, n, base), keys in records.items():
        board, lines, spin, swap = move_board(rows(b), p, p, keys, rules)
        assert board == rows(a) and lines == n and not swap and len(keys) <= 15
        assert score(n, spin, bool(n and not a), 4, -1)[1] == base
        assert b.bit_count() + 4 - a.bit_count() == 10 * n
        assert d in (6, 7, 8, 9)
    return [(*k, v) for k, v in sorted(records.items())], statistics


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("cover_library", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    rules = shapes_and_kicks()
    geometry = tiles(rules[0])
    atlas = {tuple(row["lines"]): row["actions"] for row in load(ATLAS)["arcs"]}
    compatible, counts = census(atlas, CoverCounter(args.cover_library, geometry))
    print(counts, flush=True)
    hosts, old_hashes = host_boards()
    print({d: len(masks) for d, masks in hosts.items()}, flush=True)
    records, stats = build_records(atlas, hosts, compatible, geometry, rules)
    print(stats, len(records), flush=True)
    result = dict(
        inputs={
            p.name: digest(p)
            for p in (ATLAS, NINTH, DISCOVERY, WILDCARD, args.cover_library)
        },
        baseline=old_hashes,
        census=counts,
        host_boards={d: len(m) for d, m in hosts.items()},
        compilation=stats,
        records=records,
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("xb") as f:
        f.write(
            compress(
                json.dumps(result, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )


if __name__ == "__main__":
    main()
