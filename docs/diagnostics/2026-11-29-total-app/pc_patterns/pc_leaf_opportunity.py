"""Measure geometric PC opportunities in the factual public continuations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

RECORD = np.dtype(
    [
        ("key", "<u8"),
        ("depth", "u1"),
        ("credit", "u1"),
        ("first", "u1"),
        ("count", "u1"),
    ]
)


def windows(game, table, keys):
    trajectory = game["trajectory"]
    for i, step in enumerate(trajectory[:-3]):
        board = step["board"]
        if not any(board) or any(board[:-4]):
            continue
        key = sum(row << (10 * y) for y, row in enumerate(reversed(board[-4:])))
        index = int(np.searchsorted(keys, np.uint64(key)))
        if index == len(table) or int(table[index]["key"]) != key:
            depth = 0
            count = 0
        else:
            record = table[index]
            depth, count = int(record["depth"]), int(record["count"])
        stock = sum(row.bit_count() for row in board)
        distance = next((j for j in (1, 2, 3) if (4 * j + stock) % 10 == 0), 0)
        if not distance:
            continue
        suffix = trajectory[i + 1 : i + distance + 1]
        reached = not any(suffix[-1]["board"])
        rows = (stock + 4 * distance) // 10
        before = step["effect"][0] if step["effect"][0] >= 4 else 0
        after = suffix[-1]["effect"][0] if suffix[-1]["effect"][0] >= 4 else 0
        surplus = (
            sum(s["effect"][3] for s in suffix)
            + after
            - before
            - 2 * sum(s["effect"][2] for s in suffix)
        )
        yield (distance, bool(depth), count, reached, surplus, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    table = np.memmap(args.table, mode="r", dtype=RECORD)
    keys = np.ascontiguousarray(table["key"])
    for report in args.reports:
        arms = json.loads(report.read_text())["arms"]
        for arm, value in arms.items():
            counts = Counter()
            for game in value["games"]:
                for depth, match, orders, reached, surplus, rows in windows(
                    game, table, keys
                ):
                    label = (
                        depth,
                        "many" if orders >= 4 else "few" if match else "none",
                    )
                    counts[label, "total"] += 1
                    counts[label, "pc"] += int(reached)
                    counts[label, "surplus"] += surplus
            print(
                report.stem,
                arm,
                sorted(
                    (
                        d,
                        strength,
                        n,
                        counts[(d, strength), "pc"],
                        round(counts[(d, strength), "surplus"] / n, 2),
                    )
                    for ((d, strength), metric), n in counts.items()
                    if metric == "total"
                ),
            )


if __name__ == "__main__":
    main()
