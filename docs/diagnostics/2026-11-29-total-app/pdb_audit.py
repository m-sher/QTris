"""Measure how frequently an approximate low-board pattern is executable on public pieces."""

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from offline_frontier import native_modules


class PCLookup:
    def __init__(self, table, height):
        native_modules()
        self.solver = import_module("_offline_qtris_native.CPublicPC").CPublicPC()
        self.records = np.fromfile(table, dtype=[("key", "<u8"), ("value", "<u4")])
        self.keys = np.ascontiguousarray(self.records["key"])
        self.height = height

    def query(self, board, pieces, bank, combo, stats, node_limit):
        if board[: -self.height].any():
            return None
        key = 0
        for row in board[-self.height :]:
            key = (key << 10) | int(row)
        i = int(self.keys.searchsorted(np.uint64(key)))
        if i == len(self.keys) or self.keys[i] != key:
            return None
        packed = int(self.records["value"][i])
        depth, first = packed & 255, (packed >> 16) & 127
        stats["table_hits"] += 1
        if not any(
            first & (1 << (int(piece) - 1))
            for piece in (pieces[0], pieces[1] or pieces[2])
        ):
            return None
        stats["first_piece_compatible"] += 1
        result = self.solver.solve(
            board, pieces, bank, combo, max_locks=depth, max_nodes=node_limit
        )
        stats["bounded_queries"] += not result.complete
        if result.found:
            stats["exact_witnesses"] += 1
        return result if result.found else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--node-limit", type=int, default=150000)
    args = parser.parse_args()
    lookup = PCLookup(args.table, 4)
    output = {}
    for path in args.reports:
        stats = Counter()
        positives = []
        for episode in json.loads(path.read_text())["baseline"]["episodes"]:
            events = episode["trajectory"]
            for j, event in enumerate(events):
                stats["locks"] += 1
                plan = lookup.query(
                    np.array(event["board"], np.uint16),
                    event["pieces"],
                    event["bank"],
                    event["combo"],
                    stats,
                    args.node_limit,
                )
                if plan is None:
                    continue
                n = len(plan.moves)
                realized = events[j : j + n]
                if len(realized) == n:
                    finished = not any(realized[-1]["post_board"])
                    stats["pc_by_same_horizon"] += finished
                    actual = sum(step["effect"][3] for step in realized)
                    potential = int(plan.effects[:, 3].sum())
                    stats["witness_minus_actual_immediate_attack"] += potential - actual
                positives.append(
                    dict(
                        seed=episode["seed"],
                        lock=j,
                        depth=n,
                        effects=plan.effects.tolist(),
                    )
                )
        output[str(path)] = dict(counts=stats, positives=positives)
        print(path.name, dict(stats), flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
