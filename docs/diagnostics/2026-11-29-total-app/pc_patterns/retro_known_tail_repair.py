"""Search all exact public-first outcomes at a PC10 stop using CPublicPC."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from known_book_keycheck import core
from retro_book import LOCKS, payable
from retro_boundary_value import visible
from retro_public_chain import observed
from retro_reentry import load_rollout
from retro_variable_recovery import unique_stops


@dataclass(frozen=True)
class Lock:
    keys: tuple
    effect: tuple
    board: tuple | None


@dataclass(frozen=True)
class Child:
    board: tuple
    hold: int
    bank: int
    combo: int
    locks: tuple
    attack: int
    rows: int
    first_rank: int
    cost: float


def load_pc():
    path = Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv/CPublicPC.py"
    spec = spec_from_file_location("_qtris_tail_exact", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.CPublicPC()


def public_supply(stop):
    depth = stop["depth"]
    shown = tuple(stop["visible"])
    if depth == 4 and stop["hold"]:
        return shown
    bag = stop["remainder"]
    if depth == 3 and stop["hold"] and bag.bit_count() == 1:
        return (*shown, bag.bit_length())
    return ()


def ordered_children(engine, stop, shown):
    root = Child(
        (0,) * (40 - len(stop["board"])) + tuple(stop["board"]),
        stop["hold"],
        stop["bank"],
        stop["combo"],
        (),
        0,
        0,
        0,
        0,
    )
    frontier = [root]
    stats = []
    for layer in range(len(shown) - 5):
        if not frontier:
            break
        visible_pieces = shown[layer : layer + 6]
        words = [
            [visible_pieces[0], parent.hold, *visible_pieces[1:]] for parent in frontier
        ]
        batch = engine.enumerate(
            [parent.board for parent in frontier],
            words,
            [parent.bank for parent in frontier],
            [parent.combo for parent in frontier],
        )
        admitted = 0
        distinct = {}
        first_rank = 0
        for i, parent in enumerate(frontier):
            before, after = batch.offsets[i : i + 2]
            effects = batch.effects[before:after]
            live_keep = (effects[:, 4] == 0) & (effects[:, 0] >= parent.bank)
            slots = np.flatnonzero(live_keep)
            admitted += len(slots)
            strength = np.lexsort(
                (batch.board_cost[before + slots], -effects[slots, 3])
            )
            for slot in slots[strength] + before:
                bank, combo, lines, generated, _ = map(int, batch.effects[slot])
                board = tuple(map(int, batch.boards[slot]))
                rows = parent.rows + lines
                if sum(bool(row) for row in board) + rows > 4:
                    continue
                hold = int(batch.next_pieces[slot, 1])
                key = board, hold, bank, combo
                attack = generated + parent.attack
                previous = distinct.get(key)
                if previous is not None and previous.attack >= attack:
                    continue
                keys = tuple(int(k) for k in batch.keys[slot] if k != 11)
                path = parent.locks + (
                    Lock(keys, tuple(map(int, batch.effects[slot])), board),
                )
                cost = float(batch.board_cost[slot])
                inherited = first_rank if layer == 0 else parent.first_rank
                if layer == 0:
                    first_rank += 1
                distinct[key] = Child(
                    board, hold, bank, combo, path, attack, rows, inherited, cost
                )
        stats.append(dict(legal=admitted, distinct_row_feasible=len(distinct)))
        frontier = sorted(
            distinct.values(),
            key=lambda child: (-child.attack, child.cost, child.first_rank),
        )
    return frontier, stats


def verify_plan(environment, case, shown, locks):
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=case["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()

    def play(keys):
        raw = np.full(15, 11, dtype=np.int64)
        raw[: len(keys)] = keys
        return env._step(raw)

    for lock in case["steps"]:
        assert visible(state.observation["pieces"]) == visible(lock["pieces"])
        state = play(lock["keys"])
        assert tuple(map(int, state.observation["pieces"])) == tuple(
            lock["pieces_after"]
        )
        assert not env._episode_ended
    stop, entry = case["stop"], case["cycle_entry"]
    _, hold, bank, combo, pending, board = observed(state)
    assert (hold, bank, combo, pending, board) == (
        stop["hold"],
        stop["bank"],
        stop["combo"],
        0,
        tuple(stop["board"]),
    )
    generated = case["generated"] - entry["generated"]
    replay = []
    for i, lock in enumerate(locks):
        assert shown[i] == int(state.observation["pieces"][0])
        assert hold
        expected_hold = shown[i] if lock.keys[0] == 1 else hold
        state = play(lock.keys)
        _, next_hold, after, combo, pending, board = observed(state)
        lines, attack = int(state.reward["clear"]), int(state.reward["attack"])
        assert not pending and after >= bank and not env._episode_ended
        assert next_hold == expected_hold
        assert (after, combo, lines, attack, 0) == lock.effect
        if lock.board is not None:
            assert board == lock.board[-len(board) :]
        bank = after
        hold = next_hold
        generated += attack
        replay.append(dict(keys=lock.keys, effect=lock.effect, board=board, hold=hold))
    assert not any(board) and stop["depth"] + len(locks) == LOCKS
    net = payable(bank) - payable(entry["bank"])
    return dict(
        generated=generated,
        net_payable=net,
        credit=generated + net,
        total_app=(generated + net) / LOCKS,
        locks=replay,
        hold=hold,
        bank=bank,
    )


def search_case(case, engine, pc, args, environment):
    stop, entry = case["stop"], case["cycle_entry"]
    shown = public_supply(stop)
    assert shown and stop["depth"] + len(shown) == LOCKS
    assert sum(row.bit_count() for row in stop["board"]) == 4 * stop["depth"]
    started = perf_counter()
    children, layers = ordered_children(engine, stop, shown)
    until = started + args.root_ms / 1000
    work = Counter()
    found = {}
    final_unknown = set(range(len(children)))
    attempted = set()
    first_witness = None
    best_80 = best_200 = None

    def sweep(todo, per_child_ms):
        nonlocal best_80, best_200, first_witness
        for i in todo:
            budget = min(per_child_ms, (until - perf_counter()) * 1000)
            if budget <= 0:
                return
            child = children[i]
            attempted.add(i)
            remaining = shown[len(child.locks) :]
            words = [remaining[0], child.hold, *remaining[1:], 1]
            assert len(remaining) == 5 and child.hold
            result = pc.solve(
                child.board,
                words,
                child.bank,
                child.combo,
                max_locks=5,
                max_nodes=args.nodes,
                timeout_ms=budget,
            )
            work["calls"] += 1
            work["nodes"] += result.nodes
            if result.complete:
                final_unknown.discard(i)
                work["exhausted_queries"] += 1
            else:
                work[f"limited_{result.limited_by}"] += 1
            if not result.found:
                continue
            assert len(result.keys) == 5
            path = child.locks + tuple(
                Lock(
                    tuple(int(k) for k in keys if k != 11),
                    tuple(map(int, effect)),
                    None,
                )
                for keys, effect in zip(result.keys, result.effects, strict=True)
            )
            gross = child.attack + sum(
                lock.effect[3] for lock in path[len(child.locks) :]
            )
            gross += case["generated"] - entry["generated"]
            credit = gross + payable(path[-1].effect[0]) - payable(entry["bank"])
            ready = (perf_counter() - started) * 1000
            if first_witness is None:
                first_witness = ready
            previous = found.get(i)
            if previous is None or credit > previous[0]:
                found[i] = credit, ready, path, child.first_rank
            if ready <= 80:
                best_80 = credit if best_80 is None else max(best_80, credit)
            if ready <= 200:
                best_200 = credit if best_200 is None else max(best_200, credit)

    sweep(range(len(children)), args.child_ms)
    sweep(sorted(final_unknown), args.retry_ms)
    record = dict(
        seed=case["seed"],
        arm=case["arm"],
        lock=stop["lock"],
        depth=stop["depth"],
        board=stop["board"],
        visible=shown,
        hold=stop["hold"],
        bank=stop["bank"],
        combo=stop["combo"],
        remainder=stop["remainder"],
        layers=layers,
        work=work,
        first_witness_ms=first_witness,
        best_80ms=best_80,
        best_200ms=best_200,
        root_ms=(perf_counter() - started) * 1000,
        attempted_children=len(attempted),
        untested_children=len(children) - len(attempted),
        exhausted_children=len(children) - len(final_unknown),
        unresolved_children=len(final_unknown),
        winning_children=len(found),
        status="found"
        if found
        else "unknown"
        if final_unknown
        else "proved_impossible",
    )
    if found:
        credit, _, path, first_rank = max(
            found.values(), key=lambda x: (x[0], -x[3], -x[1])
        )
        record["witness"] = verify_plan(environment, case, shown, path)
        assert record["witness"]["credit"] == credit
        record["best_first_rank"] = first_rank
        record["width8_has_witness"] = any(x[3] < 8 for x in found.values())
    return record


def summarize(rows):
    statuses = Counter(r["status"] for r in rows)
    found = [r for r in rows if r["status"] == "found"]
    return dict(
        roots=len(rows),
        statuses=statuses,
        existence_bound=(len(found), len(found) + statuses["unknown"]),
        breadth=sum(r["layers"][0]["legal"] for r in rows),
        unresolved_children=sum(r["unresolved_children"] for r in rows),
        untested_children=sum(r["untested_children"] for r in rows),
        found_by_80ms=sum(r["best_80ms"] is not None for r in rows),
        found_by_200ms=sum(r["best_200ms"] is not None for r in rows),
        worth_12_by_80ms=sum((r["best_80ms"] or 0) >= 12 for r in rows),
        worth_12_by_200ms=sum((r["best_200ms"] or 0) >= 12 for r in rows),
        worth_12=sum(r["witness"]["credit"] >= 12 for r in found),
        productive_over_1=sum(r["witness"]["generated"] > 10 for r in found),
        width8_found=sum(r["width8_has_witness"] for r in found),
        by_credit=Counter(r["witness"]["credit"] for r in found),
        median_ms=median([r["root_ms"] for r in rows]) if rows else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--root-ms", type=float, default=1000)
    parser.add_argument("--child-ms", type=float, default=8)
    parser.add_argument("--retry-ms", type=float, default=75)
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--max-roots", type=int)
    parser.add_argument("--depth", type=int, choices=(3, 4))
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.root_ms, args.child_ms, args.retry_ms, args.nodes) <= 0
    ):
        parser.error("Use a fresh output and positive budgets")
    docs = [json.loads(path.read_text()) for path in args.runs]
    cases, _ = unique_stops(docs)
    eligible = [case for case in cases if public_supply(case["stop"])]
    selected = [
        case
        for case in eligible
        if args.depth is None or case["stop"]["depth"] == args.depth
    ]
    engine, pc, environment = load_rollout(), load_pc(), core()
    rows = []
    for case in selected[: args.max_roots]:
        row = search_case(case, engine, pc, args, environment)
        rows.append(row)
        print(
            row["seed"],
            row["lock"],
            row["depth"],
            row["status"],
            row["winning_children"],
            row["unresolved_children"],
            round(row["root_ms"], 1),
            row.get("witness", {}).get("credit"),
            flush=True,
        )
    assert "tensorflow" not in sys.modules
    report = dict(
        eligible=len(eligible),
        ineligible=len(cases) - len(eligible),
        source_hashes={
            path.name: sha256(path.read_bytes()).hexdigest() for path in args.runs
        },
        budgets=vars(args)
        | {"output": str(args.output), "runs": list(map(str, args.runs))},
        summary={d: summarize([r for r in rows if r["depth"] == d]) for d in (3, 4)},
        rows=rows,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
