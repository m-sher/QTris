"""Compile all executable no-clear setup orders for the sixteen-credit mixed bursts."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import score, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import rows
from terminal_tsd_pc2_atlas import unit
from tsd_discovery_overlay import build_prefixes
from tsd_pc2_flexible_tapes import Flexible


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    data = json.loads(gzip.decompress(args.catalog.read_bytes()))
    assert data["threshold"] == 16
    rules = shapes_and_kicks()
    family = Flexible(dict(pc=[], tsd=[], builds=[]), rules)
    classes = set()
    for row in data["boards"]:
        for opt in row["options"]:
            for counts in opt["prefix_counts"]:
                inventory = sum(n * unit(p) for p, n in enumerate(counts, 1))
                classes.add((tuple(opt["word"]), row["mask"], inventory))
    print("building", len(classes), flush=True)
    pools, add, physical = build_prefixes(classes, family)
    available = {(w, b) for w, b, _ in physical}
    for row in data["boards"]:
        for opt in row["options"]:
            if (tuple(opt["word"]), row["mask"]) not in available:
                continue
            before = row["mask"]
            for i, (n, step) in enumerate(
                zip(opt["lines"], opt["actions"], strict=True)
            ):
                after = step["after"]
                _, base, hard = score(n, step["spin"], not after, 4, -1)
                assert hard and (not after) == (i == len(opt["lines"]) - 1)
                add(
                    10 - len(opt["lines"]) + i,
                    before,
                    after,
                    step["piece"],
                    n,
                    base,
                    step["keys"],
                )
                before = after
    records = []
    for d, layer in sorted(pools.items()):
        for (b, a, p, n, base), keys in sorted(layer.items()):
            board, lines, spin, swap = move_board(rows(b), p, p, keys, rules)
            assert board == rows(a) and n == lines and not swap
            assert score(n, spin, not a, 4, -1)[1] == base
            records.append((d, b, a, p, n, base, keys))
    result = dict(
        catalog=sha256(args.catalog.read_bytes()).hexdigest(),
        seeds=[],
        classes=len(classes),
        physical=len(physical),
        distinct_boards=len({b for _, b, _ in physical}),
        records=records,
    )
    with args.output.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(result, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )
    print(len(physical), result["distinct_boards"], len(records), flush=True)


if __name__ == "__main__":
    main()
