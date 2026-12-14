"""Evaluate external bot proposals with public observations and exact QTris locks."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from native_preview import payable, rank_fallback
from offline_frontier import BITS, classify_productive, native_modules, piece_stream
from pc_patterns.tsd_pc2 import cells

PIECES = "?IJLOSTZ"
ROTATIONS = {"north": 0, "east": 1, "south": 2, "west": 3}
CC2_ORIGINS = {
    "I": ((-1, -2), (-2, -2), (-2, -1), (-1, -1)),
    "O": ((0, 0), (0, -1), (-1, -1), (-1, 0)),
}


def external_footprint(location):
    if "cells" in location:
        return frozenset(map(tuple, location["cells"]))
    piece = location["type"]
    rotation = ROTATIONS[location["orientation"]]
    dx, dy = CC2_ORIGINS.get(piece, ((-1, -1),) * 4)[rotation]
    x, y = location["x"] + dx, location["y"] + dy
    if piece == "O":
        return frozenset((x + a, y + b) for a in range(2) for b in range(2))
    top = y + (3 if piece == "I" else 2)
    return frozenset((x + a, top - b) for b, a in cells(piece, rotation))


def qtris_footprint(piece, move):
    _, rotation, column, landing, _ = map(int, move)
    shape = cells(piece, rotation)
    x = column - min(a for _, a in shape)
    return frozenset((x + a, 39 - landing - b) for b, a in shape)


def spin_class(piece, spin):
    if piece == "T":
        return {"none": 0, "mini": 1, "full": 2}[spin]
    return 0 if spin == "none" else 3


def select(batch, pieces, bank, ranked, pose_only):
    active, hold, next_piece = map(int, pieces[:3])
    by_pose = {}
    for index, move in enumerate(batch.moves):
        piece = PIECES[(hold or next_piece) if move[0] else active]
        key = (piece, bool(move[0]), qtris_footprint(piece, move))
        by_pose.setdefault(key, []).append(index)
    skipped = Counter()
    for match_spin in (True, False) if pose_only else (True,):
        for order, (rank, entry) in enumerate(ranked):
            location = entry["location"]
            piece = location["type"]
            swap = entry.get("hold", piece != PIECES[active])
            if hold == active:
                swap = False
            candidates = by_pose.get((piece, swap, external_footprint(location)), ())
            spin = spin_class(piece, entry["spin"])
            for index in candidates:
                move, effect = batch.moves[index], batch.effects[index]
                if int(move[4]) != spin and match_spin:
                    continue
                if effect[-1] or effect[0] < bank:
                    skipped["exact_gate"] += 1
                    continue
                return (
                    index,
                    "bot" if match_spin else "bot_pose_only",
                    order,
                    rank,
                    skipped,
                )
            skipped["unmatched_or_rejected"] += 1
    return rank_fallback(batch, bank), "fallback", None, None, skipped


@contextmanager
def engine_process(args):
    if args.engine == "sold":
        bridge = Path(__file__).with_name("sold_slear_bridge.mjs")
        command = [
            args.node,
            str(bridge),
            str(args.lab),
            str(args.wasm),
            str(args.selections),
            str(args.ms or 0),
        ]
    else:
        command = [
            str(args.fusion),
            str(args.width),
            str(args.depth),
            str(args.ms or 0),
            args.fusion_attack,
        ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(
            os.environ,
            RAYON_NUM_THREADS=str(args.threads),
            QTRIS_SOLD_BAG=args.sold_bag,
        ),
    )
    try:
        ready = json.loads(process.stdout.readline() or "{}")
        if not ready.get("ready"):
            raise RuntimeError("External bot bridge failed to initialize")

        def propose(request):
            process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            process.stdin.flush()
            reply = json.loads(process.stdout.readline() or "{}")
            if "moves" not in reply:
                raise RuntimeError(
                    str(reply.get("error", "External bot bridge exited"))
                )
            return reply

        yield propose, ready["profile"]
    finally:
        process.stdin.close()
        process.wait(timeout=10)
        process.stdout.close()


def observe(mask, draws):
    for piece in draws:
        mask = mask or 127
        bit = 1 << (int(piece) - 1)
        if not mask & bit:
            raise ValueError("Public queue history violates seven-bag draws")
        mask ^= bit
    return mask


def play_game(args, seed, rollout, rng, propose, retro=None):
    raw = piece_stream(rng, seed, args.steps + 8)
    board = np.zeros(40, dtype=np.uint16)
    remainder = observe(0, raw[:6])
    bank = combo = -1
    draw, hold, died = 0, 0, False
    counts, timings, bot_timings, trajectory = Counter(), [], [], []
    planner = None
    if getattr(args, "paid_combo", False):
        if retro is not None:
            raise ValueError("Select one setup override per game")
        from paid_combo_plan import PaidComboOverride

        planner = PaidComboOverride(
            width=args.paid_combo_width,
            depth=args.paid_combo_depth,
            min_app=args.paid_combo_min_app,
            max_plans=args.paid_combo_max_plans,
        )
    for lock in range(args.steps):
        started = perf_counter()
        pieces = np.r_[raw[draw], hold, raw[draw + 1 : draw + 6]]
        batch = rollout.enumerate([board], [pieces], [bank], [combo])
        if not len(batch.moves):
            died = True
            break
        reply = propose(
            {
                "board": board[::-1].tolist(),
                "active": PIECES[pieces[0]],
                "hold": PIECES[hold] if hold else None,
                "preview": [PIECES[piece] for piece in pieces[2:]],
                "bank": bank,
                "combo": combo,
                "lock": lock,
                "remaining": [
                    PIECES[p] for p in range(1, 8) if remainder & (1 << (p - 1))
                ],
            }
        )
        index, reason, order, rank, skipped = select(
            batch, pieces, bank, reply["moves"], args.pose_only
        )
        proposal_elapsed = (perf_counter() - started) * 1000
        override = None
        if planner is not None:
            baseline = index
            deadline = min(started + 0.097, perf_counter() + args.paid_combo_ms / 1000)
            index, override = planner.select(
                rollout,
                batch,
                board,
                pieces,
                bank,
                combo,
                baseline,
                locks_left=args.steps - lock,
                deadline=deadline,
            )
            if override is not None:
                planner.counts["committed_locks"] += 1
                planner.counts["changed_choices"] += index != baseline
                reason = override
        if retro is not None:
            book_choice = retro.select(
                batch,
                board,
                pieces,
                bank,
                combo,
                remainder,
                index,
                lock,
                args.steps - lock,
                started,
            )
            if book_choice is not None:
                index, reason = book_choice, "retro_book"
        keys = batch.keys[index].tobytes()
        elapsed = (perf_counter() - started) * 1000
        timings.append(elapsed)
        bot_timings.append(reply["ms"])
        counts["over_100_ms"] += elapsed > 100
        counts[reason] += 1
        counts["no_bot_move"] += reply["status"] != "move"
        if reply["status"] != "move":
            counts[f"bot_{reply['status']}:{reply['reason']}"] += 1
        counts["bot_nonfirst"] += order is not None and order > 0
        counts["bot_candidates"] += len(reply["moves"])
        search = reply.get("search") or {}
        reuse = search.get("reuse") or {}
        counts["bot_selections"] += int(search.get("actualSelections", 0))
        counts["bot_reused"] += bool(reuse.get("reused"))
        if "reason" in reuse:
            counts[f"bot_reuse:{reuse['reason']}"] += 1
        counts.update(skipped)
        move = batch.moves[index]
        after_bank, after_combo, rows, attack, died = map(int, batch.effects[index])
        after = batch.boards[index]
        label, uplift, difficult = classify_productive(
            rows, int(move[4]), bank, after_bank, attack, int(BITS[after].sum())
        )
        counts[label] += 1
        counts["attack"] += attack
        counts["productive"] += attack if difficult else 0
        counts["combo_uplift"] += uplift if difficult else 0
        counts["breaks"] += bank >= 0 > after_bank
        if override is not None:
            planner.counts["actual_uplift"] += uplift if difficult else 0
            planner.counts["actual_attack"] += attack
        used_hold = bool(move[0])
        if used_hold != bool(keys[0] == 1):
            raise RuntimeError(
                "Native lock hold descriptor disagrees with the key path"
            )
        counts["holds"] += used_hold
        counts["empty_holds"] += used_hold and hold == 0
        counts["occupied_holds"] += used_hold and hold != 0
        advance = 1 + int(used_hold and hold == 0)
        remainder = observe(remainder, raw[draw + 6 : draw + 6 + advance])
        draw += advance
        hold = int(pieces[0]) if used_hold else hold
        after_pieces = np.r_[raw[draw], hold, raw[draw + 1 : draw + 6]]
        native_pieces = batch.next_pieces[index]
        known = native_pieces != -1
        if not np.array_equal(native_pieces[known], after_pieces[known]):
            raise RuntimeError("Native lock disagrees with the public piece advance")
        if args.trajectory or args.verify:
            trajectory.append(
                {
                    "move": move.tolist(),
                    "keys": list(keys),
                    "effect": batch.effects[index].tolist(),
                    "board": after.tolist(),
                    "pieces_before": pieces.tolist(),
                    "pieces_after": after_pieces.tolist(),
                    "draw_advance": advance,
                    "bot_rank": rank,
                    "decision_ms": elapsed,
                    "proposal_and_gate_ms": proposal_elapsed,
                    "bot_ms": reply["ms"],
                    "reason": reason,
                    "bot_status": reply["status"],
                    "bot_reason": reply["reason"],
                    "bot_reuse": reuse,
                }
            )
            if override is not None:
                trajectory[-1]["paid_combo_baseline_move"] = batch.moves[
                    baseline
                ].tolist()
                trajectory[-1]["paid_combo_changed_choice"] = index != baseline
        board, bank, combo = after, after_bank, after_combo
        if died:
            break
    if args.verify:
        verify_game(seed, trajectory)
    ending = 0 if died else payable(bank)
    locks = len(timings)
    result = {
        "seed": seed,
        "locks": locks,
        "died": bool(died),
        "terminal_bank": bank,
        "payable": ending,
        "terminal_hold": PIECES[hold] if hold else None,
        "total_app": (counts["attack"] + ending) / locks if locks else None,
        "counts": dict(counts),
    }
    for name, values in (("decision_ms", timings), ("bot_ms", bot_timings)):
        result[name] = (
            dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100])))
            if len(values)
            else {}
        )
    if args.trajectory:
        result["trajectory"] = trajectory
    if planner is not None:
        planner.counts["pending_at_end"] += bool(planner.remaining)
        result["paid_combo"] = dict(planner.counts)
    if retro is not None:
        result["retro_book"] = retro.report()
    return result


def verify_game(seed, trajectory):
    from qtris.survival.game import MatchedEnv, PressureLaw

    env = MatchedEnv(seed, PressureLaw(), len(trajectory))
    bits = np.uint16(1) << np.arange(10, dtype=np.uint16)
    for i, record in enumerate(trajectory, 1):
        if not np.array_equal(env.public()["pieces"], record["pieces_before"]):
            raise RuntimeError(f"Public pieces diverged before seed {seed}, lock {i}")
        lock = env.play(np.asarray(record["keys"], dtype=np.int64))
        _, combo, _ = lock.observation["b2b_combo_garbage"]
        effect = [lock.bank, int(combo), lock.lines, lock.attack, int(lock.died)]
        board = ((env._board != 0) * bits).sum(axis=1, dtype=np.uint16)
        if (
            effect != record["effect"]
            or not np.array_equal(board, record["board"])
            or not np.array_equal(lock.observation["pieces"], record["pieces_after"])
        ):
            raise RuntimeError(f"Exact key replay diverged at seed {seed}, lock {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--engine",
        choices=("sold", "fusion"),
        default="sold",
        help="Sold Slear is the project comparator. The Fusion adapter is historical.",
    )
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--wasm", type=Path)
    parser.add_argument("--fusion", type=Path, help="Historical bridge executable")
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--fusion-attack", choices=("tetra-league", "flat-b2b"), default="tetra-league"
    )
    parser.add_argument("--node", default="node")
    parser.add_argument("--selections", type=int, default=256)
    parser.add_argument("--sold-bag", choices=("public", "gui"), default="public")
    parser.add_argument("--ms", type=int)
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--pose-only", action="store_true")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--paid-combo", action="store_true")
    parser.add_argument("--paid-combo-width", type=int, default=24)
    parser.add_argument("--paid-combo-depth", type=int, choices=(4, 5), default=5)
    parser.add_argument("--paid-combo-min-app", type=float, default=1.2)
    parser.add_argument("--paid-combo-max-plans", type=int, default=8)
    parser.add_argument("--paid-combo-ms", type=float, default=20)
    args = parser.parse_args()
    if args.engine == "sold" and (args.lab is None or args.wasm is None):
        parser.error("Sold Slear requires --lab and --wasm")
    if args.engine == "fusion" and args.fusion is None:
        parser.error(
            "Fusion requires --fusion pointing to the native bridge executable"
        )
    if not 1 <= args.depth <= 6 or min(args.width, args.threads) < 1:
        parser.error("Expected positive beam width and 1–6 public locks")
    if not 1 <= args.selections <= 1_000_000 or min(args.count, args.steps) < 1:
        parser.error("Expected positive game and selection counts")
    if args.ms is not None and not 10 <= args.ms <= 10_000:
        parser.error("Expected a 10–10,000 ms search budget")
    if args.paid_combo:
        if args.engine == "sold" and args.sold_bag != "public":
            parser.error("--paid-combo requires the public Sold Slear bag mode")
        if (
            not 1 <= args.paid_combo_width <= 128
            or not 0 <= args.paid_combo_min_app < np.inf
            or args.paid_combo_max_plans < 1
            or not 0 < args.paid_combo_ms < 100
        ):
            parser.error(
                "Invalid paid combo width, APP floor, game limit or time budget"
            )
    rollout, rng = native_modules()
    save_candidate = args.engine == "sold"
    play_options = argparse.Namespace(**vars(args))
    play_options.trajectory = args.trajectory or save_candidate
    with engine_process(args) as (propose, profile):
        engine = rollout(max_holes=50)
        games = [
            play_game(play_options, seed, engine, rng, propose)
            for seed in range(args.seed, args.seed + args.count)
        ]
    identity = (
        {
            "engine": "sold-slear-1.4-public-five",
            "wasm_sha256": sha256(args.wasm.read_bytes()).hexdigest(),
            "sold_bag": args.sold_bag,
        }
        if args.engine == "sold"
        else {
            "engine": "fusion-7c0d2a4-public-five",
            "bridge_sha256": sha256(args.fusion.read_bytes()).hexdigest(),
        }
    )
    summaries = [
        {name: value for name, value in game.items() if name != "trajectory"}
        for game in games
    ]
    report = {
        **identity,
        "profile": profile,
        "pose_only": args.pose_only,
        "verified_matched_env": args.verify,
        "games": games if args.trajectory else summaries,
    }
    if args.paid_combo:
        aggregate = Counter()
        for game in games:
            aggregate.update(game["paid_combo"])
        report["paid_combo"] = {
            "width": args.paid_combo_width,
            "depth": args.paid_combo_depth,
            "min_debt_adjusted_app": args.paid_combo_min_app,
            "max_plans_per_game": args.paid_combo_max_plans,
            "query_budget_ms": args.paid_combo_ms,
            "counts": dict(aggregate),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if save_candidate:
        from qtris.demo.replay_archive import archive_evaluation

        archive_evaluation(
            games,
            title=f"Sold Slear · {args.selections} selections",
            cap=args.steps,
            source=args.output,
        )
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
