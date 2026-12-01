"""Compare bounded public downstack policies after an exact zero-pressure release."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter

import numpy as np

from chain_audit import PIECES, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import digest, independent_step, lock_keys, volume
from pressure_preterminal_audit import fast_holes, height, living
from retro_book import payable, revealed
from retro_drought_approach import Move, production
from retro_reentry import load_rollout
from retro_rollout_helpers import raw_tail
from visible_survival_audit import (
    Native,
    place,
    real_replay,
    replay_native,
    root,
    scalar_locks,
)


SEED = 465936900
RELEASE = 187
HORIZON = 64
COLS = 1 << np.arange(10, dtype=np.uint16)
ROW = np.arange(40)[:, None]
BITS = np.asarray([n.bit_count() for n in range(1024)])
ARMS = (
    "witness_scalar",
    "geometry_one",
    "rolling_six",
    "witness_rolling",
    "recovery_six",
)


@dataclass(frozen=True)
class Node:
    board: tuple
    hold: int
    bank: int
    combo: int
    moves: tuple = ()
    clears: int = 0
    cumulative_cost: float = 0


def route_from_proof(proof):
    b, e, k, h = proof["route"]
    return tuple(
        Move(tuple(board), hold, *effects[:4], lock_keys(keys))
        for board, effects, keys, hold in zip(b, e, k, h, strict=True)
    )


def features(boards, native_cost):
    occupied = (boards[:, :, None] & COLS) != 0
    column = np.where(occupied.any(axis=1), 40 - occupied.argmax(axis=1), 0)
    roughness = np.abs(np.diff(column, axis=1)).sum(axis=1)
    enclosed = np.rint((native_cost - column.sum(axis=1) - 2 * roughness) / 8).astype(
        int
    )
    assert np.all(enclosed >= 0)
    peak, center = column.max(axis=1), column[:, 3:7].max(axis=1)
    single_gap = boards[:, :, None] == (1023 ^ COLS)
    top = (40 - column)[:, None, :]
    open_wells = (single_gap & (ROW < top)).sum(axis=1)
    floor_clears = (single_gap & (ROW < top) & (ROW >= top - 4)).sum(axis=1)
    return dict(
        height=peak,
        center=center,
        enclosed=enclosed,
        roughness=roughness,
        surface=column.sum(axis=1),
        cells=BITS[boards].sum(axis=1),
        open_well=open_wells.max(axis=1),
        landing_clears=floor_clears.max(axis=1),
    )


def order(f, clears, hold, visible, ply):
    extra = np.maximum(f["center"] - 14, 0)
    reserve = (
        1.5 * (hold == 1) * (f["open_well"] >= 4) if 1 not in visible[ply + 1 :] else 0
    )
    return (
        13 * f["enclosed"]
        + 2.3 * f["center"]
        + 0.6 * extra**2
        + 2.7 * f["height"]
        + 0.45 * f["surface"]
        + 0.8 * f["roughness"]
        + 0.25 * f["cells"]
        - 1.6 * f["open_well"]
        - 3.0 * clears
        - reserve
    )


def select(engine, start, visible, depth, width, budget_ms, scalar=False, flex=False):
    began = perf_counter()
    deadline = began + budget_ms / 1000
    retained = [start]
    best = None
    info = dict(depth=0, evaluated=0, timed_out=False)
    exhausted = False
    for ply in range(depth):
        queue = visible[ply:]
        batch = engine.enumerate(
            [p.board for p in retained],
            [(queue[0], p.hold, *queue[1:], *([1] * ply)) for p in retained],
            [p.bank for p in retained],
            [p.combo for p in retained],
        )
        owners = np.repeat(np.arange(len(retained)), np.diff(batch.offsets))
        bank, combo, lines, attack, died = batch.effects.T
        before = np.asarray([p.bank for p in retained])
        valid = np.flatnonzero((died == 0) & (bank >= before[owners]))
        info["evaluated"] += len(owners)
        if not len(valid):
            exhausted = True
            info["any_living"] = bool(len(died) and np.any(died == 0))
            break
        cells = batch.boards[valid]
        hold = batch.next_pieces[valid, 1]
        total = lines[valid] + np.asarray([p.clears for p in retained])[owners[valid]]
        if scalar:
            costs = (
                batch.board_cost[valid]
                - 3 * attack[valid]
                - 0.6 * np.maximum(combo[valid], 0)
            )
        else:
            f = features(cells, batch.board_cost[valid])
            costs = order(f, total, hold, visible, ply)
            if flex:
                costs -= 3 * f["landing_clears"]
                if start.bank < 0:
                    costs += (
                        8
                        * np.maximum(f["height"] - 12, 0)
                        * (bank[valid] >= 0)
                        * (f["landing_clears"] < 4)
                    )
            costs += (
                0.12 * np.asarray([p.cumulative_cost for p in retained])[owners[valid]]
            )
        buffers = {}
        chosen = []
        for j in np.argsort(costs, kind="stable"):
            i = valid[j]
            identity = cells[j].tobytes(), int(hold[j]), int(bank[i]), int(combo[i])
            if identity in buffers:
                continue
            parent = retained[owners[i]]
            keys = lock_keys(batch.keys[i].tolist())
            board = tuple(map(int, cells[j]))
            move = Move(
                board,
                int(hold[j]),
                int(bank[i]),
                int(combo[i]),
                int(lines[i]),
                int(attack[i]),
                keys,
            )
            item = Node(
                board,
                move.hold,
                move.bank,
                move.combo,
                (*parent.moves, move),
                int(total[j]),
                float(costs[j]),
            )
            buffers[identity] = item
            chosen.append(item)
            if len(chosen) == width:
                break
        assert chosen
        best = chosen[0]
        retained = chosen
        info["depth"] = ply + 1
        if perf_counter() >= deadline and ply + 1 < depth:
            info["timed_out"] = True
            break
    info.update(exhausted=exhausted, milliseconds=(perf_counter() - began) * 1000)
    return best.moves if best else (), info


def view_board(board):
    return dict(
        height=height(board),
        enclosed=fast_holes(tuple(board)),
        cells=volume(board),
        center=height(tuple(row & 120 for row in board)),
    )


def play(engine, proof, rules, env, seed, origin, raw, fixed, arm, args):
    shown, hold, board, bank, combo = origin
    start_bank = bank
    steps = []
    counts = Counter()
    plans = []
    latencies = []
    pending = ()
    recovered = None
    stable = 0
    exit_reason = "horizon"
    for i in range(HORIZON + 1):
        t = perf_counter()
        if i < len(fixed) and (i == 0 or arm.startswith("witness_")):
            move = fixed[i]
            label = "fixed_release" if i == 0 else "fixed_witness"
            pending = (
                fixed[1:] if i == 0 and arm in {"rolling_six", "recovery_six"} else ()
            )
        else:
            visible = raw[i : i + 6]
            node = Node(tuple(board), hold, bank, combo)
            short = (
                arm == "geometry_one"
                or arm == "witness_scalar"
                or recovered is not None
            )
            scalar = arm == "witness_scalar" or recovered is not None
            depth = 1 if short else 6
            path, info = select(
                engine,
                node,
                visible,
                depth,
                1 if short else args.width,
                args.budget_ms,
                scalar,
                arm == "recovery_six",
            )
            plans.append(dict(lock=RELEASE + i, **info))
            label = "scalar" if scalar else "geometry_one" if short else "rolling_six"
            if len(path) < depth and bank >= 0 and height(board) >= 19:
                left = min(args.proof_ms, max(0.0, 88 - (perf_counter() - t) * 1000))
                warrant = (
                    proof.run(board, visible, hold, bank, combo, ms=left)
                    if left > 0
                    else {"status": 3}
                )
                counts[f"proof_{warrant['status']}"] += 1
                if warrant["status"] == 2:
                    path = route_from_proof(warrant)
                    assert path[0].bank < bank
                    label = "licensed_release"
            if pending and len(path) < depth and len(pending) >= len(path):
                path = pending
                label = "prior_certified"
            if not path:
                exit_reason = (
                    "no_preserving_move" if info.get("any_living") else "no_living_move"
                )
                break
            move, *pending = path
        before = bank
        event = move.record()
        event["action_reason"] = label
        board, bank, combo, hold = independent_step(
            list(board), raw[i], hold, bank, combo, event, rules
        )
        assert hold == move.hold and living(tuple(board), tuple(board))
        if bank < before:
            assert label in {"fixed_release", "licensed_release"}
        counts[label] += 1
        metrics = view_board(board)
        stable = (
            stable + 1 if metrics["height"] <= 12 and metrics["enclosed"] <= 10 else 0
        )
        if stable >= 3 and recovered is None:
            recovered = RELEASE + i
            pending = ()
        steps.append(dict(**event, **metrics, lock=RELEASE + i))
        latencies.append((perf_counter() - t) * 1000)
    production(env, seed, origin, raw, dict(steps=steps))
    end = steps[-1]
    return dict(
        arm=arm,
        survived_post_release=len(steps) - 1,
        end_lock=end["lock"],
        reason=exit_reason,
        recovery_lock=recovered,
        realized_attack=sum(s["effect"][3] for s in steps),
        terminal_payable=payable(end["effect"][0]) if exit_reason == "horizon" else 0,
        start_bank=start_bank,
        terminal_bank=end["effect"][0],
        final_height=end["height"],
        final_enclosed=end["enclosed"],
        final_cells=end["cells"],
        counts=counts,
        milliseconds=latencies,
        plans=plans,
        steps=steps,
    )


def suite(game, native, rollout, rules, env, args):
    index = RELEASE - 1
    board, shown, hold, bank, combo = root(game, index)
    proof = native.run(board, shown, hold, bank, combo, ms=args.proof_ms)
    assert proof["status"] == 2
    fixed = route_from_proof(proof)
    assert fixed[0].attack == 41 and fixed[0].bank < bank
    replay_native(proof, game, index, rules, env)
    real_replay(
        game, 0, [e["keys"] for e in game["trajectory"]], rules, env, legal=False
    )
    cursor = sum(
        1 + int(event["keys"][0] == 1 and not event["pieces_before"][1])
        for event in game["trajectory"][:index]
    )
    raw = tuple(map(PIECES.index, seed_draws(SEED, cursor + HORIZON + 8)))
    factual = raw[cursor:]
    assert factual[:6] == shown
    discovered = revealed(0, raw[: cursor + 6])
    context = dict(
        seed=SEED, lock=RELEASE, public=(shown, discovered, hold, bank, combo)
    )
    origin = shown, hold, board, bank, combo
    bags = [
        factual,
        *[
            raw_tail(context, i, HORIZON + 8, "zero-release-follow-v1")
            for i in range(args.tails)
        ],
    ]
    assert len(set(w[: HORIZON + 7] for w in bags)) == len(bags)
    all_runs = []
    for order, tape in enumerate(bags):
        assert tape[:6] == shown
        items = []
        for arm in args.arms:
            row = play(
                rollout, native, rules, env, SEED, origin, tape, fixed, arm, args
            )
            items.append(row)
            print(
                order,
                arm,
                row["survived_post_release"],
                row["reason"],
                row["recovery_lock"],
                row["final_height"],
                row["final_enclosed"],
                row["counts"],
                flush=True,
            )
        all_runs.append(dict(tail=order, raw=tape, arms=items))
    return dict(
        context=context,
        source_original_death=game["locks"],
        proof=proof,
        initial=view_board(board),
        cases=all_runs,
    )


def summarize(data):
    arms = defaultdict(list)
    for case in data["cases"]:
        for row in case["arms"]:
            arms[row["arm"]].append(row)
    out = {}
    for arm, rows in arms.items():
        latencies = [t for r in rows for t in r["milliseconds"]]
        plans = [p for r in rows for p in r["plans"]]
        full = sum(r["survived_post_release"] == HORIZON for r in rows)
        out[arm] = dict(
            full=full,
            total=len(rows),
            alive_locks=[r["survived_post_release"] for r in rows],
            recovery=[r["recovery_lock"] for r in rows],
            median_ms=median(latencies),
            p95_ms=quantiles(latencies, n=100, method="inclusive")[94],
            max_ms=max(latencies),
            full_six=sum(p["depth"] == 6 for p in plans),
            timeouts=sum(p["timed_out"] for p in plans),
        )
    return out


def verify_receipt(game, native, rules, path, args):
    data = json.loads(path.read_bytes())
    assert data["source_sha256"] == digest(args.source)
    assert data["proof_sha256"] == digest(args.visible_library)
    board, shown, hold, bank, combo = root(game, RELEASE - 1)
    native_release = native.run(board, shown, hold, bank, combo, ms=args.proof_ms)
    assert native_release["status"] == 2
    assert native_release["route"] == data["proof"]["route"]
    initial = Node(board, hold, bank, combo)
    terminals = {}
    checked_cases, release_receipts = 0, []
    for case in data["cases"]:
        raw = tuple(case["raw"])
        assert raw[:6] == shown
        for current in case["arms"]:
            labels = dict(tail=case["tail"], arm=current["arm"])
            state = initial
            for i, event in enumerate(current["steps"]):
                if event["action_reason"] in ("fixed_release", "licensed_release"):
                    assert event["effect"][0] < state.bank
                    if i:
                        warrant = native.run(
                            state.board,
                            raw[i : i + 6],
                            state.hold,
                            state.bank,
                            state.combo,
                            ms=args.proof_ms,
                        )
                        assert warrant["status"] == 2
                        route = route_from_proof(warrant)
                        assert route[0].record() == {
                            "board": event["board"],
                            "hold": event["hold"],
                            "effect": event["effect"],
                            "keys": tuple(event["keys"]),
                        }
                        for j, move in enumerate(route):
                            after, b, c, h = independent_step(
                                list(state.board),
                                raw[i + j],
                                state.hold,
                                state.bank,
                                state.combo,
                                move.record(),
                                rules,
                            )
                            assert living(tuple(after), tuple(after))
                            state = Node(tuple(after), h, b, c)
                        release_receipts.append(
                            dict(
                                **labels,
                                lock=RELEASE + i,
                                nodes=warrant["nodes"],
                                keys=list(route[0].keys),
                                effect=route[0].record()["effect"],
                                witness=[move.record() for move in route],
                            )
                        )
                state = Node(tuple(event["board"]), event["hold"], *event["effect"][:2])
            if current["reason"] != "no_living_move":
                continue
            checked_cases += 1
            active = raw[len(current["steps"])]
            identity = state.board, state.hold, state.bank, state.combo, active
            if identity not in terminals:
                paths = 0
                for swap in (False, True) if active != state.hold else (False,):
                    piece = state.hold if swap else active
                    for cells, spin in scalar_locks(state.board, piece, swap, rules):
                        after, _ = place(
                            state.board, cells, spin, state.bank, state.combo
                        )
                        assert not living(after, after)
                        paths += 1
                terminals[identity] = dict(
                    **labels,
                    lock=current["end_lock"] + 1,
                    legal_placements=paths,
                    active=active,
                    hold=state.hold,
                    last_board=state.board,
                )
    return dict(
        source_receipt=digest(path),
        terminal_cases=checked_cases,
        independent_terminal_positions=list(terminals.values()),
        subsequent_licenses=release_receipts,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "visible_library", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--budget-ms", type=float, default=50)
    p.add_argument("--proof-ms", type=float, default=36)
    p.add_argument("--tails", type=int, default=8)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--verify-receipt", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output")
    source = json.loads(args.source.read_bytes())
    assert not source.get("pressure")
    (game,) = [g for g in source["episodes"] if g["seed"] == SEED and g["own_death"]]
    native, rules = Native(args.visible_library), shapes_and_kicks()
    if args.verify_receipt:
        result = verify_receipt(game, native, rules, args.verify_receipt, args)
        args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        assert "tensorflow" not in sys.modules
        print(
            len(result["independent_terminal_positions"]),
            result["terminal_cases"],
            len(result["subsequent_licenses"]),
            flush=True,
        )
        return
    data = suite(game, native, load_rollout(), rules, core(), args)
    assert "tensorflow" not in sys.modules
    result = dict(
        source_sha256=digest(args.source),
        proof_sha256=digest(args.visible_library),
        settings=dict(
            width=args.width, budget_ms=args.budget_ms, proof_ms=args.proof_ms
        ),
        summary=summarize(data),
        **data,
    )
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
