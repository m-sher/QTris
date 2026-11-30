"""Audit six- and seven-lock perfect clears on public, occupied-hold positions."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bridge_teacher import (
    Budget,
    Database,
    State,
    Stream,
    bridge,
    collect_edges,
    credit,
    dedup,
    propose,
)
from chain_frontier import offline
from retro_book import revealed


def visible(pieces, remainder):
    draws = (pieces[0], *pieces[2:])
    if remainder.bit_count() == 1:
        draws += (remainder.bit_length(),)
    return draws


def routes(engine, db, state, draws, n, args):
    if not state.hold or n > len(draws):
        raise ValueError("The entire searched horizon must be publicly determined")
    volume = sum(int(row).bit_count() for row in state.board)
    rows, extra = divmod(volume + 4 * n, 10)
    if extra or np.count_nonzero(state.board) > rows:
        return []
    # Native enumeration reads five preview slots even at the terminal lock.
    stream = Stream(np.asarray((*draws, *([1] * 6)), dtype=np.int32))
    budget = Budget(args.nodes, args.seconds)
    states = [state]
    for ply in range(1, n - 2):
        proposed = []
        left = n - ply
        for layer in collect_edges(engine, stream, states, budget, args.batch):
            cells = offline().BITS[layer.boards].sum(axis=1)
            cost = layer.cost
            volume_bound = (
                np.count_nonzero(layer.boards, axis=1) <= (cells + 4 * left) // 10
            )
            score = layer.attack + layer.bank - 0.06 * cost + 0.13 * cells
            if left == 3:
                match = db.match(stream, layer.boards, layer.cursor, layer.hold, left)
                volume_bound &= match >= 0
                score += np.maximum(0, match)
            proposed.extend(
                propose(layer, np.flatnonzero(volume_bound), score, 3 * args.width)
            )
        states = dedup(proposed, args.width)
        if not states:
            return []
    return list(bridge(engine, db, stream, states, 3, budget, args))


def ledger(steps, bank):
    rows = sum(s["effect"][2] for s in steps)
    attack = sum(s["effect"][3] for s in steps)
    growth = steps[-1]["effect"][0] - bank
    return dict(
        rows=rows,
        generated=attack,
        bank_growth=growth,
        premium=attack + growth - 2 * rows,
    )


def audit(args):
    db = Database(args.table, args.recipes, 4)
    engine = offline().native_modules()[0]()
    report = []
    for g in json.loads(args.trace.read_text())["games"]:
        steps = g["trajectory"]
        mask = revealed(0, visible(steps[0]["pieces_before"], 0))
        counts, cases = Counter(), []
        for i, r in enumerate(steps):
            pieces = r["pieces_before"]
            view = visible(pieces, mask)
            mask = revealed(mask, r["pieces_after"][-r["draw_advance"] :])
            if not i or not pieces[1] or i % args.stride:
                continue
            prev = steps[i - 1]
            bank, combo = prev["effect"][:2]
            if bank < 4:
                continue
            board = np.asarray(prev["board"], dtype=np.uint16)
            rows = np.count_nonzero(board)
            volume = sum(int(b).bit_count() for b in board)
            for n in range(6, len(view) + 1):
                goal, extra = divmod(volume + 4 * n, 10)
                if extra or goal < rows or i + n > len(steps):
                    continue
                counts["compatible_roots"] += 1
                start = perf_counter()
                ends = routes(
                    engine, db, State(board, 0, pieces[1], bank, combo), view, n, args
                )
                if not ends:
                    continue
                best = max(ends, key=credit)
                route = []
                while best.previous is not None:
                    event = best.last
                    route.append(
                        dict(
                            move=event["move"],
                            keys=event["keys"],
                            effect=event["effects"],
                            board=event["board"],
                        )
                    )
                    best = best.previous
                route.reverse()
                if len(route) != n or any(route[-1]["board"]):
                    raise ValueError("Unexpected endpoint")
                base = steps[i : i + n]
                actual, found = ledger(base, bank), ledger(route, bank)
                counts["with_witness"] += 1
                cases.append(
                    dict(
                        lock=i + 1,
                        depth=n,
                        found=found,
                        actual=actual,
                        same_end_pc=not any(base[-1]["board"]),
                        ms=(perf_counter() - start) * 1000,
                        route=route,
                    )
                )
        print(g["seed"], counts, flush=True)
        report.append(dict(seed=g["seed"], counts=counts, cases=cases))
    with args.output.open("x") as f:
        json.dump(report, f, separators=(",", ":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "table", "recipes", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--nodes", type=int, default=80000)
    p.add_argument("--seconds", type=float, default=0.25)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--suffix-width", type=int, default=32)
    a = p.parse_args()
    if (
        a.output.exists()
        or min(a.width, a.stride, a.nodes, a.seconds, a.batch, a.suffix_width) <= 0
    ):
        p.error("Choose fresh output and positive limits")
    audit(a)
