"""Count executable short perfect clears on archived public MCTS leaf inputs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from column_pc_repair import ColumnPC
from terminal_index_benchmark import digest


def inspect_file(path, solver, cap):
    with np.load(path) as data:
        board = data["board"][:, :, :, 0]
        pieces = data["pieces"]
        bcg = data["state"]
        locks, rounds, hard = (data[key] for key in ("lock", "round", "hard_risk"))
    assert ((board == 0) | (board == 1)).all() and (bcg == bcg.astype(int)).all()
    rows = board.astype(np.uint16) @ (1 << np.arange(10, dtype=np.uint16))
    cells = board.sum(axis=(1, 2)).astype(int)
    height = (rows.astype(bool) * np.arange(24, 0, -1)).max(axis=1)
    ledgers = [Counter() for _ in range(3)]
    hits = []
    for n, ledger in enumerate(ledgers, 1):
        eligible = (
            (bcg[:, 0] >= 4)
            & (bcg[:, 2] == 0)
            & (pieces[:, 1] != 0)
            & (cells > 0)
            & ((cells + 4 * n) % 10 == 0)
        )
        for i in np.flatnonzero(eligible):
            active, hold, *preview = pieces[i]
            bank, combo, _ = bcg[i].astype(int)
            answer = solver.solve(
                np.pad(rows[i], (16, 0)),
                (active, *preview),
                hold,
                bank,
                combo,
                locks=n,
                min_credit=None,
                deadline=perf_counter() + cap,
            )
            ledger[answer.status] += 1
            plan = answer.plan
            if plan is not None:
                hits.append(
                    dict(
                        row=int(i),
                        lock=int(locks[i]),
                        search_round=int(rounds[i]),
                        hard_sample=bool(hard[i]),
                        depth=n,
                        cells=int(cells[i]),
                        generated=plan.generated,
                        bank_delta=plan.payable_delta,
                        credit=plan.credit,
                        first_keys=plan.steps[0].keys,
                    )
                )
    return dict(
        n=len(rows),
        max_visible_height=int(height.max()),
        roots=len(set(locks)),
        statuses=ledgers,
        hits=hits,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    manifest = args.dataset / "manifest.json"
    source = json.loads(manifest.read_bytes())
    solver = ColumnPC(args.library)
    report = dict(manifest=digest(manifest), library=digest(args.library), seeds={})
    for shard in source["shards"]:
        path = args.dataset / shard["file"]
        assert digest(path) == shard["sha256"]
        report["seeds"][shard["seed"]] = inspect_file(path, solver, 1.0)
    with args.output.open("x") as f:
        json.dump(report, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
