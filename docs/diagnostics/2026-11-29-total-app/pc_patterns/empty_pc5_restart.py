"""Audit a five-lock public restart against the attempted surplus of PC10."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import assert_live, shapes_and_kicks
from column_pc_repair import ColumnPC
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger, lock_keys
from pc10_early_pc5 import draw_positions, output, public, read, replay, solve, variant
from pc10_early_pc5_forks import PublicPath
from retro_book import payable, revealed
from retro_boundary_hold_summary import estimate
from retro_boundary_hold_value import exact, fallback, raw_tail, step_book
from retro_cold import NativePublic
from retro_reentry import load_rollout
from retro_retile_closure import digest, load
from retro_warm import PackedBook, load_library


EMPTY = (0,) * 40
TARGET = 12
FINISH_SECONDS = 0.008
TAILS = 8
ENDPOINTS = (5, 10, 20, 40)
METRICS = ("generated", "net_bank", "credit", "ending_cells", "stock_adjusted", "pcs")
PANELS = ("dev08", "rep08", "long512_08")


def certificate(result):
    if result.plan is None:
        return []
    return [
        dict(
            keys=s.keys,
            board=s.board,
            effect=[s.bank, s.combo, s.lines, s.attack, 0],
            hold=s.hold,
        )
        for s in result.plan.steps
    ]


def short_attempt(engine, board, position, horizon, min_credit, deadline):
    visible, _, hold, bank, combo = position
    return engine.solve(
        board,
        visible,
        hold,
        bank,
        combo,
        locks=horizon,
        min_credit=min_credit,
        deadline=deadline,
    )


def verified_traces(args):
    root = Path(__file__).resolve().parent.parent
    short = read(root / "public_finish_retile_closed2649_pooled16_verified.json")[
        "inputs"
    ]
    long = read(root / "public_finish_retile_closed2649_long512_08_verified.json")[
        "reports"
    ]
    sources = [getattr(args, panel) for panel in PANELS]
    hashes = [digest(p) for p in sources]
    receipts = short["actual"], short["other_actual"], long[1]["sha256"]
    if tuple(hashes) != receipts:
        raise ValueError("Inputs differ from the independently verified cohorts")
    traces = [read(p) for p in sources]
    seeds = [seed for t in traces for seed in t["seeds"]]
    expected = {
        "book_sha256": digest(args.book),
        "overlay_sha256": digest(args.closure),
        "boundary_overlay_sha256": digest(args.overlay),
        "repair_library_sha256": digest(args.repair),
    }
    if (
        len(seeds) != len(set(seeds))
        or [t["cap"] for t in traces] != [192, 192, 512]
        or any(t.get("pressure") or t.get("control_episodes") for t in traces)
        or any(t[k] != value for t in traces for k, value in expected.items())
    ):
        raise ValueError("Expected disjoint zero-garbage closed2649 panels")
    return traces


def census(traces, repair, graph, rules, environment):
    panels, candidates = {}, []
    verified = 0
    for name, trace in zip(PANELS, traces, strict=True):
        rows = []
        for game in trace["episodes"]:
            states, raw, starts = draw_positions(game, rules)
            factual = game["trajectory"]
            queries = {q["lock"]: q for q in game["book"]["queries"] if q["entering"]}
            for i, state in enumerate(states):
                if any(state[1]) or i + 5 > len(factual):
                    continue
                position = public(state)
                hold, bank = position[2:4]
                bounded = short_attempt(
                    repair, EMPTY, position, 5, 4, perf_counter() + FINISH_SECONDS
                )
                exhaustive = solve(repair, EMPTY, position, 5)
                route = exhaustive["steps"]
                live_route = certificate(bounded)
                lock = i + 1
                row = dict(
                    panel=name,
                    seed=game["seed"],
                    lock=lock,
                    public=position,
                    board=EMPTY,
                    mature=bank >= 4,
                    factual_reason=factual[i]["decision_reason"],
                    factual_query=queries.get(lock),
                    exact_ms=exhaustive["ms"],
                    bounded_ms=bounded.milliseconds,
                    bounded_status=bounded.status,
                    available_locks=len(factual) - i,
                    selected=False,
                )
                if live_route and not route:
                    raise ValueError("A timed witness escaped the exact census")
                rows.append(row)
                if not route:
                    continue
                for path in (route, live_route):
                    if path:
                        verified += replay(
                            environment,
                            row["seed"],
                            position,
                            raw[starts[i] :],
                            path,
                            EMPTY,
                            rules,
                        )
                actual = {
                    h: ledger(factual[i : i + h], bank)
                    for h in (5, 10, 40)
                    if i + h <= len(factual)
                }
                row.update(
                    exact=ledger(route, bank),
                    bounded=ledger(live_route, bank) if live_route else None,
                    factual=actual,
                    exact_steps=route,
                    bounded_steps=live_route,
                )
                if not (hold and bank >= 4):
                    continue
                action, forecast = exact(graph, graph.book.roots[0], position, TARGET)
                clockless = bool(action and forecast["target_suffixes"])
                utility = (
                    (forecast["attempted_credit"] - forecast["attempted_locks"])
                    / forecast["total_future_suffixes"]
                    if clockless
                    else 0
                )
                row.update(
                    forecast=forecast,
                    previous_rule=variant(
                        {**forecast, "source": "native"}, True, row["exact"]["credit"]
                    ),
                    pc10_admitted=clockless,
                    pc10_surplus=utility,
                )
                for result in ("exact", "bounded"):
                    report = row[result]
                    if report:
                        report["surplus"] = report["credit"] - 5
                row["selected"] = bool(
                    live_route and row["bounded"]["surplus"] > max(utility, 0)
                )
                if row["selected"]:
                    candidates.append((row, live_route, factual[i]))
        panels[name] = rows
    return panels, candidates, verified


class Continuation(PublicPath):
    def __init__(self, planner, engine, rules, repair):
        super().__init__(planner, engine, rules)
        self.repair = repair
        self.finishes = {}

    def finish(self, board, position, remaining):
        cells = sum(row.bit_count() for row in board)
        rows_above_floor = sum(bool(row) for row in board)
        key = tuple(board), position, min(6, remaining)
        if not cells or position[3] < 4:
            return []
        if key not in self.finishes:
            route = []
            deadline = perf_counter() + FINISH_SECONDS
            for n in range(1, key[2] + 1):
                rows, residue = divmod(cells + 4 * n, 10)
                if not residue and rows >= rows_above_floor:
                    route = certificate(
                        short_attempt(
                            self.repair, board, position, n, 2 * rows, deadline
                        )
                    )
                    if route:
                        break
            self.finishes[key] = route
        return self.finishes[key]

    def rollout(self, root, raw, initial):
        _, mask, hold, bank, combo = root["public"]
        start_bank = bank
        cap = ENDPOINTS[-1]
        board, route = list(EMPTY), list(initial)
        node, depth, earned = None, 0, 0
        steps, endings, pcs = [], {}, 0
        for i in range(cap):
            visible = raw[i : i + 6]
            position = visible, mask, hold, bank, combo
            entering = not route and not any(board) and cap - i >= 10
            if entering:
                node, depth, earned = self.planner.book.roots[0], 0, 0
            if node is not None:
                action, (hits, finishes) = self.query(
                    node, position, max(0, TARGET - earned)
                )
                if finishes and (not entering or hits):
                    route = [step_book(action, bank, combo)]
                    node, depth = action.states[0], depth + 1
                else:
                    if depth == 4:
                        route = certificate(
                            short_attempt(
                                self.repair,
                                board,
                                position,
                                6,
                                0,
                                perf_counter() + FINISH_SECONDS,
                            )
                        )
                    node = None
            if not route:
                route = list(self.finish(board, position, cap - i))
            move = (
                route.pop(0)
                if route
                else fallback(self.engine, board, visible, hold, bank, combo)
            )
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
                raise ValueError("Public keys failed to preserve hold or B2B")
            if not any(board):
                pcs += 1
                node = None
            elif node is not None and depth == 10:
                raise ValueError("Typed PC10 finished nonempty")
            earned += move["effect"][3] + payable(bank) - payable(before)
            steps.append(move)
            if i + 1 in ENDPOINTS:
                ending = ledger(steps, start_bank)
                endings[i + 1] = dict(
                    **ending,
                    pcs=pcs,
                    stock_adjusted=ending["credit"] + 0.3 * ending["ending_cells"],
                )
            mask = revealed(mask, raw[i + 6 : i + 7])
        return dict(ends=endings, steps=steps)


def fork(candidates, continuation, environment, rules):
    verified = 0
    receipts = []
    for root, route, factual in candidates:
        trials = []
        for trial in range(TAILS):
            raw = raw_tail(root, trial, ENDPOINTS[-1] + 8, "empty-pc5-restart-v1")
            arms = {}
            for name, initial in (("incumbent", []), ("pc5", route)):
                arm = arms[name] = continuation.rollout(root, raw, initial)
                verified += replay(
                    environment,
                    root["seed"],
                    root["public"],
                    raw,
                    arm["steps"],
                    EMPTY,
                    rules,
                )
            trials.append(dict(raw=raw, **arms))
        first_choices = [trial["incumbent"]["steps"][0] for trial in trials]
        matched = all(
            tuple(move["board"]) == tuple(factual["board"])
            and move["hold"] == factual["pieces_after"][1]
            and move["effect"] == factual["effect"]
            for move in first_choices
        )
        same_keys = all(
            lock_keys(move["keys"]) == lock_keys(factual["keys"])
            for move in first_choices
        )
        receipts.append(
            dict(
                panel=root["panel"],
                seed=root["seed"],
                lock=root["lock"],
                factual_first_effect_matched=matched,
                factual_first_keys_matched=same_keys,
                trials=trials,
            )
        )
        print(root["panel"], root["seed"], root["lock"], verified, flush=True)
    return receipts, verified


def summarize(panels, records):
    tally, paired = {}, {}
    for name, rows in panels.items():
        counts = Counter()
        for row in rows:
            counts["eligible"] += 1
            counts["mature"] += row["mature"]
            counts["exact"] += "exact" in row
            counts["mature_exact"] += row["mature"] and "exact" in row
            counts["mature_bounded"] += row["mature"] and bool(row.get("bounded"))
            counts["mature_bounded_stopped"] += row["mature"] and row[
                "bounded_status"
            ] in {"deadline", "node_limit"}
            counts["selected"] += row["selected"]
        tally[name] = counts
    for name in ("short_panels", "long512_08"):
        included = [
            r for r in records if (r["panel"] == PANELS[-1]) == (name == PANELS[-1])
        ]
        paired[name] = {}
        for h in ENDPOINTS:
            groups, missing = defaultdict(list), 0
            for row in included:
                for trial in row["trials"]:
                    a, b = [trial[k]["ends"].get(h) for k in ("pc5", "incumbent")]
                    if a is None or b is None:
                        missing += 1
                        continue
                    groups[row["seed"]].append([a[k] - b[k] for k in METRICS])
            paired[name][h] = dict(
                paired=sum(map(len, groups.values())),
                missing=missing,
                effect=dict(zip(METRICS, estimate(groups), strict=True))
                if groups
                else {},
            )
    return {"counts": tally, "paired": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dev08",
        "rep08",
        "long512_08",
        "book",
        "closure",
        "overlay",
        "library",
        "repair",
        "out",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scan-only", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report path")
    traces = verified_traces(args)
    packed = PackedBook(load(args.book, args.closure, args.overlay))
    repair, rules, environment = ColumnPC(args.repair), shapes_and_kicks(), core()
    with NativePublic(load_library(args.library), packed, 20) as graph:
        panels, candidates, source_verified = census(
            traces, repair, graph, rules, environment
        )
        print("census", summarize(panels, [])["counts"], flush=True)
        records, fork_verified = [], 0
        if candidates and not args.scan_only:
            continuation = Continuation(graph, load_rollout(), rules, repair)
            records, fork_verified = fork(candidates, continuation, environment, rules)
    if "tensorflow" in sys.modules:
        raise ValueError("CPU-only audit loaded TensorFlow")
    output(
        args.out,
        dict(
            hashes={
                name: digest(getattr(args, name))
                for name in (*PANELS, "book", "closure", "overlay", "library", "repair")
            },
            short_arm_endpoints=ENDPOINTS,
            tails=TAILS,
            panels=panels,
            forks=records,
            verified_census_locks=source_verified,
            verified_fork_locks=fork_verified,
            summary=summarize(panels, records),
        ),
    )


if __name__ == "__main__":
    main()
