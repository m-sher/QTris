"""Replay each first available interior PC5 against the active public PC10."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

from chain_audit import assert_live, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger
from pc10_early_pc5 import LONG, SHORT, output, read, replay
from retro_book import payable, revealed
from retro_boundary_hold_summary import estimate
from retro_boundary_hold_value import exact, fallback, raw_tail, step_book
from retro_cold import NativePublic
from retro_merge import board_key
from retro_reentry import load_rollout
from retro_retile_closure import digest, load
from retro_warm import PackedBook, load_library

TAILS = 4
HORIZON = 40
HORIZONS = (4, 9, 20, HORIZON)
METRICS = ("generated", "net_bank", "credit", "ending_cells", "empty", "stock_adjusted")


def candidates(data):
    for panel, rows in data["panels"].items():
        for cycle in rows["cycles"]:
            for depth in cycle["depths"]:
                if depth["book_active"] and depth["proof"]["steps"]:
                    yield panel, cycle, depth
                    break


class PublicPath:
    def __init__(self, planner, engine, rules):
        self.planner = planner
        self.engine = engine
        self.rules = rules
        self.cache = {}
        self.nodes = {pair: i for i, pair in enumerate(planner.book.nodes)}

    def query(self, node, public, target):
        key = node, public, target
        if key not in self.cache:
            action, stats = exact(self.planner, node, public, target)
            self.cache[key] = (
                action,
                (stats["target_suffixes"], stats["completed_suffixes"]),
            )
        return self.cache[key]

    def play(self, root, depth, target, earned, raw, short):
        _, mask, hold, bank, combo = root["public"]
        board = root["board"]
        start_bank = bank
        forced = root["proof"]["steps"] if short else []
        node = None if short else self.nodes[depth, board_key(tuple(board))]
        remaining = 0 if short else LONG - depth
        steps, endings = [], {}
        pcs = 0
        for i in range(HORIZON):
            visible = raw[i : i + 6]
            move, action = None, None
            if i < len(forced):
                move = forced[i]
            else:
                entering = not any(board) and node is None and i + LONG <= HORIZON
                if entering:
                    node = self.planner.book.roots[0]
                    remaining, earned, target = LONG, 0, 12 if bank >= 4 else 0
                if node is not None:
                    action, (hits, finishes) = self.query(
                        node,
                        (visible, mask, hold, bank, combo),
                        max(0, target - earned),
                    )
                    if not finishes or (entering and not hits):
                        action, node = None, None
                if action is None:
                    move = fallback(self.engine, board, visible, hold, bank, combo)
                else:
                    move = step_book(action, bank, combo)
                    node = action.states[0]
                    remaining -= 1
            if move is None:
                break
            before = bank
            board, bank, combo, hold = independent_step(
                board,
                visible[0],
                hold,
                bank,
                combo,
                {**move, "board": list(move["board"])},
                self.rules,
            )
            assert_live(board)
            if hold != move["hold"] or bank < before:
                raise ValueError("Fork failed to preserve hold or B2B")
            earned += move["effect"][3] + payable(bank) - payable(before)
            if not any(board):
                pcs += 1
            if action and remaining == 0:
                if any(board):
                    raise ValueError("Typed PC10 route closed nonempty")
                node = None
            if forced and i + 1 == len(forced) and any(board):
                raise ValueError("Short witness differs from the registered empty exit")
            steps.append(move)
            if i + 1 in HORIZONS:
                ending = ledger(steps, start_bank)
                endings[i + 1] = dict(
                    **ending,
                    empty=pcs,
                    stock_adjusted=ending["credit"] + 0.3 * ending["ending_cells"],
                )
            mask = revealed(mask, raw[i + 6 : i + 7])
        return {"steps": steps, "ends": endings}


def summarize(records):
    horizons = {}
    for h in HORIZONS:
        groups = defaultdict(list)
        absent = 0
        for row in records:
            for world in row["trials"]:
                a, b = (world[k]["ends"].get(h) for k in ("pc5", "pc10"))
                if a is None or b is None:
                    absent += 1
                    continue
                groups[row["seed"]].append([a[k] - b[k] for k in METRICS])
        horizons[h] = dict(
            paired=sum(map(len, groups.values())),
            missing=absent,
            effect=dict(zip(METRICS, estimate(groups), strict=True)) if groups else {},
        )
    return horizons


def run(args):
    loaded = read(args.scan)
    packed = PackedBook(load(args.book, args.closure, args.overlay))
    engine, rules, environment = load_rollout(), shapes_and_kicks(), core()
    rows = []
    verified = 0
    with NativePublic(load_library(args.library), packed, 20) as native:
        experiment = PublicPath(native, engine, rules)
        for panel, cycle, depth in candidates(loaded):
            if not depth["public"][2] or depth["depth"] != SHORT - HORIZONS[0]:
                raise ValueError("Report horizons need a depth-one occupied hold root")
            root = {**depth, "seed": cycle["seed"]}
            trials = []
            for trial in range(TAILS):
                raw = raw_tail(root, trial, HORIZON + 8, "interior-pc5-h40-v1")
                arms = {}
                for short, label in ((False, "pc10"), (True, "pc5")):
                    arms[label] = experiment.play(
                        root,
                        depth["depth"],
                        12 if cycle["mature"] else 0,
                        depth["sunk_credit"],
                        raw,
                        short,
                    )
                    verified += replay(
                        environment,
                        root["seed"],
                        root["public"],
                        raw,
                        arms[label]["steps"],
                        root["board"],
                        rules,
                    )
                trials.append(dict(raw=raw, **arms))
            rows.append(
                dict(
                    panel=panel,
                    seed=root["seed"],
                    entry_lock=cycle["entry_lock"],
                    decision_lock=root["lock"],
                    cold=not cycle["mature"],
                    trials=trials,
                )
            )
            print(panel, root["seed"], root["lock"], verified, flush=True)
    if "tensorflow" in sys.modules:
        raise ValueError("CPU-only fork loaded TensorFlow")
    output(
        args.out,
        dict(
            hashes={
                k: digest(getattr(args, k))
                for k in ("scan", "book", "closure", "overlay", "library")
            },
            rows=rows,
            summary=summarize(rows),
            verified_locks=verified,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("scan", "book", "closure", "overlay", "library", "out"):
        parser.add_argument(flag, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report file")
    run(args)


if __name__ == "__main__":
    main()
