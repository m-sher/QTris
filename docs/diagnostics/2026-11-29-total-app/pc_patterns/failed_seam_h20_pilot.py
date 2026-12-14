"""Measure exact empty H20 witnesses at prospective failed seams."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_audit import assert_live, payable, seed_draws, shapes_and_kicks
from column_pc_repair import COLS, ColumnPC
from known_book_keycheck import core, replay
from mcts_pc_options import digest, independent_step, ledger, public_roots, volume
from retro_book import revealed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
frontier_module = import_module("offline_frontier")
BITS = frontier_module.BITS
Frontier = frontier_module.Frontier

HORIZON = 20
WIDTH = 72
LANE_SECONDS = 0.700
TAIL_LOCKS = 6
TAIL_CALLS = 24
TAIL_SECONDS = 0.007
TAIL_NODES = 50_000
PIECES = " IJLOSTZ"


@dataclass(frozen=True)
class Root:
    seed: int
    seam: int
    offset: int
    board: list
    bank: int
    combo: int
    pieces: tuple
    mask: int
    prefix: dict
    original: list
    raw: tuple
    horizon: int = HORIZON
    whole_target: int = 36

    @property
    def target(self):
        return self.whole_target - self.prefix["credit"]

    @property
    def rows(self):
        return (volume(self.board) + 4 * self.horizon) // 10

    @property
    def cap_credit(self):
        return sum(1 + 7 * (4 + max(self.combo + i, 0)) // 4 for i in range(self.rows))

    def metadata(self):
        return {
            "seed": self.seed,
            "seam_lock": self.seam,
            "root_lock": self.offset,
            "board": self.board,
            "bank": self.bank,
            "combo": self.combo,
            "pieces": self.pieces,
            "mask": self.mask,
            "cells": volume(self.board),
            "prefix": self.prefix,
            "available_locks": len(self.original),
            "tail_credit_target": self.target,
            "tail_credit_upper_bound": self.cap_credit,
            "original_ends_empty": len(self.original) == self.horizon
            and not any(self.original[-1]["board"]),
        }


@dataclass(frozen=True)
class Edge:
    parent: int
    step: dict


def cohort(path, rules):
    source = json.loads(path.read_text())
    if source["cap"] != 512 or len(source["episodes"]) != 8:
        raise ValueError("Expected the fixed eight-game 512-lock panel")
    roots = []
    for game in source["episodes"]:
        steps = game["trajectory"]
        if len(steps) != 512 or game["censored"]:
            raise ValueError("Expected every archived game to be complete")
        raw_seed = tuple(PIECES.index(p) for p in seed_draws(game["seed"], 520))
        seam = None
        for offset, board, bank, combo, pieces, mask in public_roots(game, rules):
            if not any(board):
                seam = None if bank < 4 else (offset, bank)
            if seam is None or offset != seam[0] + 10:
                continue
            original = steps[offset : offset + HORIZON]
            raw = tuple(step["pieces_before"][0] for step in original)
            if not pieces[1] or any(not step["pieces_before"][1] for step in original):
                raise ValueError("A mature root requires occupied hold")
            visible = (pieces[0], *pieces[2:])
            if raw[: min(len(raw), 6)] != visible[: min(len(raw), 6)]:
                raise ValueError("The factual tail disagrees with the public preview")
            if raw != raw_seed[offset + 1 : offset + 1 + len(raw)]:
                raise ValueError("The factual tail disagrees with the seeded bag")
            revealed(mask, raw[6:])
            roots.append(
                Root(
                    game["seed"],
                    seam[0],
                    offset,
                    board,
                    bank,
                    combo,
                    pieces,
                    mask,
                    ledger(steps[seam[0] : offset], seam[1]),
                    original,
                    raw,
                )
            )
    return roots


def fixed_selection(roots):
    by_seed = defaultdict(list)
    for root in roots:
        if len(root.raw) == HORIZON:
            by_seed[root.seed].append(root)
    return [
        root
        for seed in sorted(by_seed)
        for root in sorted(
            by_seed[seed],
            key=lambda r: sha256(f"H20-v1:{seed}:{r.offset}".encode()).digest(),
        )[:2]
    ]


def verify(root, steps, rules):
    if len(steps) != root.horizon:
        raise ValueError("Teacher witness differs from the fixed horizon")
    board, hold, bank, combo = root.board, root.pieces[1], root.bank, root.combo
    for i, (active, step) in enumerate(zip(root.raw, steps, strict=True)):
        previous_bank = bank
        board, bank, combo, hold = independent_step(
            board, active, hold, bank, combo, step, rules
        )
        assert_live(board)
        if bank != previous_bank + int(step["effect"][2] > 0):
            raise ValueError("Teacher witness breaks the mature bank")
        if "hold" in step and hold != step["hold"]:
            raise ValueError("Independently replayed hold differs from teacher")
        if "pieces_after" in step and hold != step["pieces_after"][1]:
            raise ValueError("Independently replayed hold differs from archive")
        if len(step["keys"]) > 15 or (i == root.horizon - 1 and any(board)):
            raise ValueError("Teacher witness fails keys or empty endpoint")
    recap = ledger(steps, root.bank)
    if recap["rows"] != root.rows or recap["credit"] > root.cap_credit:
        raise ValueError("Teacher witness violates a necessary accounting bound")
    return {
        **recap,
        "bank": bank,
        "whole_credit": recap["credit"] + root.prefix["credit"],
        "steps": steps,
    }


def initial(root, forced):
    if forced:
        record = root.original[0]
        bank, combo, _, attack, _ = record["effect"]
        board, hold = record["board"], record["pieces_after"][1]
        history = [[Edge(-1, record)]]
    else:
        board, hold, bank, combo, attack = (
            root.board,
            root.pieces[1],
            root.bank,
            root.combo,
            0,
        )
        history = []
    return (
        Frontier(
            np.array([board], dtype=np.uint16),
            np.array([hold], dtype=np.int32),
            np.array([len(history)], dtype=np.int32),
            np.array([bank], dtype=np.int32),
            np.array([combo], dtype=np.int32),
            np.array([attack], dtype=np.int32),
            np.zeros(1, dtype=np.float32),
        ),
        history,
    )


def steps_for(history, state):
    path = []
    for edges in reversed(history):
        edge = edges[state]
        path.append(edge.step)
        state = edge.parent
    return path[::-1]


def feasible(boards, remaining):
    material = BITS[boards].sum(axis=1, dtype=np.int32)
    cells = material + remaining * 4
    rows = cells // 10
    allowed = (cells % 10 == 0) & (np.count_nonzero(boards, axis=1) <= rows)
    indices = np.flatnonzero(allowed)
    bottom = boards[indices, -12:]
    columns = np.count_nonzero(bottom[:, :, None] & COLS, axis=1)
    upper = boards[indices, :-12]
    if np.any(upper):
        columns += np.count_nonzero(upper[:, :, None] & COLS, axis=1)
    indices = indices[np.all(columns <= rows[indices, None], axis=1)]
    return indices, material[indices]


def select(boards, hold, combo, credit, cells, cost, remaining):
    indices = np.arange(len(boards))
    height = np.where(cells > 0, 40 - np.argmax(boards != 0, axis=1), 0)
    holes = height * 10 - cells
    shape = 0.07 * holes + 0.18 * height + 0.18 * cost
    stock_weight = 0.10 if remaining > 9 else 0
    merit = credit + stock_weight * cells - shape + 0.7 * np.clip(combo, 0, 4)
    material = credit - (0.13 if remaining > 7 else 0.20) * cells - 1.3 * shape
    order = np.lexsort((indices, -merit))
    states = np.column_stack((boards, hold, combo + 1)).astype(np.uint16)
    blobs = np.ascontiguousarray(states[order]).view(f"V{states.shape[1] * 2}").ravel()
    _, first = np.unique(blobs, return_index=True)
    distinct = order[np.sort(first)]
    if len(distinct) <= WIDTH:
        return distinct, len(distinct)
    chosen = distinct[: WIDTH * 2 // 3]
    alternate = distinct[WIDTH * 2 // 3 :]
    by_solvency = alternate[np.lexsort((alternate, -material[alternate]))]
    return np.concatenate((chosen, by_solvency[: WIDTH - len(chosen)])), len(distinct)


def expand(frontier, stream, depth, engine, horizon):
    batch = engine.enumerate(
        frontier.boards, frontier.observations(stream), frontier.bank, frontier.combo
    )
    parents = np.repeat(np.arange(len(frontier.bank)), np.diff(batch.offsets))
    bank, combo, rows, attack, dead = batch.effects.T
    keeps = np.flatnonzero((dead == 0) & (bank == frontier.bank[parents] + (rows > 0)))
    viable, cells = feasible(batch.boards[keeps], horizon - depth - 1)
    edges = keeps[viable]
    parent = parents[edges]
    boards = batch.boards[edges]
    hold = batch.next_pieces[edges, 1]
    if np.any(batch.next_pieces[edges, 0] != stream[depth + 1]):
        raise ValueError("Teacher rollout advanced beyond its known cursor")
    total = frontier.attack[parent] + attack[edges]
    cost = batch.board_cost[edges]
    chosen, distinct = select(
        boards,
        hold,
        combo[edges],
        total + bank[edges],
        cells,
        cost,
        horizon - depth - 1,
    )
    stats = Counter(
        enumerated=len(parents),
        death=int(np.count_nonzero(dead)),
        broken=len(parents) - len(keeps) - int(np.count_nonzero(dead)),
        impossible_stock=len(keeps) - len(edges),
        duplicate=len(edges) - distinct,
        width_pruned=distinct - len(chosen),
    )
    selected = edges[chosen]
    records = [
        Edge(
            int(parents[i]),
            {
                "keys": batch.keys[i].tolist(),
                "move": batch.moves[i].tolist(),
                "board": batch.boards[i].tolist(),
                "effect": batch.effects[i].tolist(),
                "hold": int(batch.next_pieces[i, 1]),
            },
        )
        for i in selected
    ]
    return (
        Frontier(
            boards[chosen],
            hold[chosen],
            np.full(len(chosen), depth + 1, dtype=np.int32),
            bank[selected],
            combo[selected],
            total[chosen],
            cost[chosen],
        ),
        records,
        stats,
    )


def tail_witnesses(root, frontier, history, finisher, deadline, stats):
    credit = frontier.attack + frontier.bank - root.bank
    cells = BITS[frontier.boards].sum(axis=1)
    orders = (
        np.lexsort((np.arange(len(cells)), -credit, cells))[: TAIL_CALLS // 2],
        np.lexsort((np.arange(len(cells)), cells, -credit))[: TAIL_CALLS // 2],
    )
    for target_only, order in enumerate(orders):
        for i in order:
            if perf_counter() >= deadline:
                return
            minimum = max(0, root.target - int(credit[i])) if target_only else 0
            result = finisher.solve(
                frontier.boards[i],
                root.raw[-TAIL_LOCKS:],
                int(frontier.hold[i]),
                int(frontier.bank[i]),
                int(frontier.combo[i]),
                locks=TAIL_LOCKS,
                deadline=min(deadline, perf_counter() + TAIL_SECONDS),
                min_credit=minimum,
                max_nodes=TAIL_NODES,
            )
            stats[result.status] += 1
            stats["nodes_visited"] += result.nodes
            if result.plan is None:
                continue
            steps = [
                {
                    "keys": list(step.keys),
                    "board": list(step.board),
                    "hold": step.hold,
                    "effect": [step.bank, step.combo, step.lines, step.attack, 0],
                }
                for step in result.plan.steps
            ]
            yield int(credit[i]) + result.plan.credit, steps_for(history, i) + steps


def search(root, forced, archived, engine, finisher, rules):
    start = perf_counter()
    deadline = start + LANE_SECONDS
    frontier, history = initial(root, forced)
    stream = np.array((*root.raw, *((root.raw[-1],) * 6)), dtype=np.int32)
    counts, tails = Counter(), Counter()
    best_path = None
    best_credit = archived["credit"] if archived else -1
    status = "complete"
    for depth in range(len(history), root.horizon):
        if perf_counter() >= deadline:
            status = "deadline"
            break
        frontier, edges, new_counts = expand(
            frontier, stream, depth, engine, root.horizon
        )
        counts.update(new_counts)
        history.append(edges)
        if not len(edges):
            break
        if depth + 1 == root.horizon - TAIL_LOCKS:
            for credit, path in tail_witnesses(
                root, frontier, history, finisher, deadline, tails
            ):
                if credit > best_credit:
                    best_credit, best_path = credit, path
        if depth + 1 == root.horizon:
            values = frontier.attack + frontier.bank - root.bank
            i = int(np.argmax(values))
            if values[i] > best_credit:
                best_credit, best_path = int(values[i]), steps_for(history, i)
    spent = perf_counter() - start
    if spent >= LANE_SECONDS:
        status = "deadline"
    if status == "complete" and counts["width_pruned"]:
        status = "width_pruned"
    witness = verify(root, best_path, rules) if best_path else archived
    if witness is not None and witness["credit"] != best_credit:
        raise ValueError("Teacher ranking disagrees with independent score")
    if forced and witness:
        for key in ("board", "effect"):
            if witness["steps"][0][key] != root.original[0][key]:
                raise ValueError("Forced first lock differs from the factual outcome")
        if witness["steps"][0]["keys"] != root.original[0]["keys"]:
            raise ValueError("Forced first keys differ from the factual route")
    return {
        "status": status,
        "reached_depth": len(history),
        "elapsed_ms": round(spent * 1000, 3),
        "counts": dict(counts),
        "exact_tail": dict(tails),
        "proven_unreachable": status == "complete" and witness is None,
        "proven_below_target": (
            root.cap_credit < root.target
            or status == "complete"
            and (witness is None or best_credit < root.target)
        ),
        "witness": witness,
        "uses_original_witness": witness is not None and best_path is None,
    }


def comparison(root, original, free, forced):
    free_witness = free["witness"]
    forced_witness = forced["witness"]
    free_credit = free_witness["credit"] if free_witness else None
    forced_credit = forced_witness["credit"] if forced_witness else None
    same_first = None
    if free_witness:
        candidate = free_witness["steps"][0]
        hold = candidate.get("hold", root.original[0]["pieces_after"][1])
        same_first = (
            candidate["board"] == root.original[0]["board"]
            and candidate["effect"] == root.original[0]["effect"]
            and hold == root.original[0]["pieces_after"][1]
        )
    return {
        "original_tail_credit": original["credit"] if original else None,
        "free_tail_credit": free_credit,
        "forced_tail_credit": forced_credit,
        "paired_witness_difference": (
            free_credit - forced_credit
            if free_credit is not None and forced_credit is not None
            else None
        ),
        "free_first_matches_factual": same_first,
    }


def verify_production(report, path):
    if report["source_sha256"] != digest(path):
        raise ValueError("Game-core replay source differs from the pilot")
    archive = json.loads(path.read_text())
    games = {game["seed"]: game["trajectory"] for game in archive["episodes"]}
    environment = core()
    checked = []
    for row in report["pilot"]:
        seed, offset = row["seed"], row["root_lock"]
        horizon = row.get("horizon", HORIZON)
        raw = seed_draws(seed, offset + horizon + 7)
        for lane in ("free", "forced"):
            witness = row[lane]["witness"]
            if witness is None:
                continue
            steps = games[seed][:offset] + witness["steps"]
            generated = sum(step["effect"][3] for step in steps)
            board_bank = witness["bank"]
            game = {
                "seed": seed,
                "raw": raw,
                "segments": [
                    {
                        "steps": [
                            {
                                "keys": record["keys"]
                                + [11] * (15 - len(record["keys"])),
                                "effect": record["effect"],
                                "after": record["board"],
                            }
                            for record in steps
                        ]
                    }
                ],
                "completed_locks": offset + horizon,
                "gross_attack": generated,
                "terminal_bank": board_bank,
                "total_credit": generated + payable(board_bank),
            }
            result = replay(game, environment)
            checked.append({**result, "root_lock": offset, "lane": lane})
    if "tensorflow" in sys.modules:
        raise RuntimeError("CPU teacher replay imported TensorFlow")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--census-only", action="store_true")
    parser.add_argument("--verify-report", action="store_true")
    args = parser.parse_args()
    if args.verify_report:
        report = json.loads(args.output.read_text())
        report["production_replays"] = verify_production(report, args.source)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{len(report['production_replays'])} game-core witness replays verified")
        return
    rules = shapes_and_kicks()
    roots = cohort(args.source, rules)
    selected = fixed_selection(roots)
    panel_slots = {(r.seed, r.offset): i for i, r in enumerate(selected)}
    report = {
        "source": str(args.source),
        "source_sha256": digest(args.source),
        "library_sha256": digest(args.library),
        "protocol": "failed-seam-h20-pilot.md",
        "roots": [
            {**root.metadata(), "pilot_slot": panel_slots.get((root.seed, root.offset))}
            for root in roots
        ],
        "pilot": [],
    }
    if not args.census_only:
        rollout, _ = frontier_module.native_modules()
        engine, finisher = rollout(), ColumnPC(args.library)
        for i, root in enumerate(selected):
            original = (
                verify(root, root.original, rules)
                if not any(root.original[-1]["board"])
                else None
            )
            lanes = {}
            order = ("free", "forced") if i % 2 == 0 else ("forced", "free")
            for lane in order:
                lanes[lane] = search(
                    root, lane == "forced", original, engine, finisher, rules
                )
            recap = comparison(root, original, **lanes)
            report["pilot"].append(
                {
                    "seed": root.seed,
                    "root_lock": root.offset,
                    "root_raw_teacher_only": root.raw,
                    "target_tail_credit": root.target,
                    "lane_order": order,
                    **recap,
                    **lanes,
                }
            )
            print(
                f"{root.seed}/{root.offset} target {root.target}"
                f" free {recap['free_tail_credit']} [{lanes['free']['status']}]"
                f" forced {recap['forced_tail_credit']} [{lanes['forced']['status']}]"
                f" archived {recap['original_tail_credit']}",
                flush=True,
            )
    if not args.census_only:
        report["production_replays"] = verify_production(report, args.source)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
