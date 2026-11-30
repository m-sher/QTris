"""Compare alternate fallback afterboards at identical public roots and lock economy."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
from hashlib import sha256


def min_locks(board):
    cells = sum(row.bit_count() for row in board)
    rows = sum(bool(row) for row in board)
    for n in range(101):
        filled = cells + 4 * n
        if filled % 10 == 0 and filled // 10 >= rows:
            return n
    raise ValueError("Invalid public board for this zero-garbage game")


def paid(bank):
    return bank if bank >= 4 else 0


def collect(files, horizon):
    forks = defaultdict(lambda: defaultdict(dict))
    source_hashes = {}
    for path in files:
        data = path.read_bytes()
        r = json.loads(data)
        if r.get("pressure") or r.get("cap", 0) < 192:
            continue
        episodes = r.get("episodes", [])
        if not episodes or any(
            len(e.get("trajectory", [])) != e["locks"] for e in episodes
        ):
            continue
        source_hashes[path.name] = sha256(data).hexdigest()
        for game in episodes:
            if game["censored"] or game["own_death"] or game["breaks"]:
                continue
            trace = game["trajectory"]
            for i in range(1, len(trace) - horizon + 1):
                step, before = trace[i], trace[i - 1]
                pieces = step["pieces_before"]
                if (
                    step["decision_reason"] != "anytime_mcts"
                    or not pieces[1]
                    or before["effect"][0] < 4
                    or not any(before["board"])
                ):
                    continue
                # Equal hold, board material, score, clears, and both end counters.
                # Grouping by index and full piece observation also fixes future raw draws.
                key = (
                    game["seed"],
                    i,
                    tuple(before["board"]),
                    tuple(pieces),
                    tuple(before["effect"][:2]),
                    step["pieces_after"][1],
                    tuple(step["effect"]),
                )
                board = tuple(step["board"])
                tail = trace[i : i + horizon]
                route = tuple(tuple(s["keys"]) for s in tail)
                credits = (
                    sum(s["effect"][3] for s in tail)
                    + paid(tail[-1]["effect"][0])
                    - paid(before["effect"][0])
                )
                stock = sum(row.bit_count() for row in tail[-1]["board"])
                forks[key][board][route] = (
                    credits,
                    stock,
                    int(any(not any(s["board"]) for s in tail)),
                )
    return forks, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--horizon", type=int, default=30)
    args = parser.parse_args()
    forks, sources = collect(args.traces, args.horizon)
    counts, by_seed = Counter(), defaultdict(list)
    for root, boards in forks.items():
        if len(boards) < 2:
            continue
        counts["different_physical_outcome"] += 1
        pairs = []
        for (a, ta), (b, tb) in combinations(boards.items(), 2):
            da, db = min_locks(a), min_locks(b)
            if da == db:
                continue
            if da > db:
                ta, tb, da, db = tb, ta, db, da
            va = [mean(col) for col in zip(*ta.values())]
            vb = [mean(col) for col in zip(*tb.values())]
            credit, stock, pc = [x - y for x, y in zip(va, vb)]
            pairs.append((db - da, credit, stock, credit + 0.3 * stock, pc))
        if pairs:
            counts["different_distance"] += 1
            by_seed[root[0]].append([mean(x) for x in zip(*pairs)])
    seeds = {k: [mean(x) for x in zip(*v)] for k, v in by_seed.items()}
    record = dict(
        horizon=args.horizon,
        sources=sources,
        counts=counts,
        roots_by_seed={k: len(v) for k, v in by_seed.items()},
        columns=[
            "reduction_in_minimum_locks",
            "raw_credit",
            "terminal_cells",
            "stock_adjusted_credit",
            "pc_within_horizon",
        ],
        seed_means=seeds,
        mean_over_seeds=[mean(x) for x in zip(*seeds.values())],
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
