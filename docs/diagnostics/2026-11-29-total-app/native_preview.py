"""Run weighted five-preview teachers with exact zero-garbage native playback."""

import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from offline_frontier import BITS, classify_productive, native_modules, piece_stream


WEIGHTS = dict(
    attack=24.0,
    surplus=0.0,
    combo=0.0,
    pc=0.0,
    geometry=1.0,
    risk=1.0,
    spin=1.0,
    chain=1.0,
    t_clear=0.0,
    t_waste=0.0,
)


def parse_profile(argument):
    name, _, changes = argument.partition(":")
    profile = WEIGHTS.copy()
    try:
        if not name:
            raise ValueError("missing profile name")
        if changes:
            for pair in changes.split(","):
                key, value = pair.split("=", 1)
                value = float(value)
                if (
                    key not in profile
                    or not np.isfinite(value)
                    or not 0 <= value <= 1e4
                ):
                    raise ValueError(f"invalid {key} weight")
                profile[key] = value
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return name, profile


def native_preview(database=None, db_height=4, db_scale=0.0):
    directory = Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv"
    library = ctypes.CDLL(str(next(directory.glob("b2b_search*.so"))))
    try:
        weighted = library.b2b_preview_scores_weighted_c
    except AttributeError as exc:
        raise RuntimeError(
            "Rebuild tetrisenv to enable weighted preview scoring"
        ) from exc

    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags="C_CONTIGUOUS")

    i, f = ctypes.c_int, array(np.float32)
    weighted.argtypes = [
        array(np.uint16),
        i,
        i,
        array(np.int32),
        i,
        i,
        i,
        array(np.int32),
        i,
        i,
        i,
        ctypes.c_double,
        f,
        f,
    ]
    weighted.restype = i
    original = library.b2b_preview_scores_c
    original.argtypes = weighted.argtypes[:-1]
    original.restype = i
    if database is None:
        keys = np.empty(0, np.uint64)
        values = np.empty(0, np.uint32)
        db_scale = 0.0
    else:
        records = np.fromfile(database, dtype=[("board", "<u8"), ("value", "<u4")])
        if database.stat().st_size != 12 * len(records) or not len(records):
            raise ValueError("Expected packed 12-byte reverse records")
        keys = np.ascontiguousarray(records["board"], dtype=np.uint64)
        values = np.ascontiguousarray(records["value"], dtype=np.uint32)
        if (
            np.any(keys[1:] <= keys[:-1])
            or np.any((values & 255) < 1)
            or np.any((values & 255) > 3)
            or np.any(keys >> (10 * db_height))
        ):
            raise ValueError("Unexpected reverse table keys or depth")
    lookup = library.b2b_preview_scores_guided_c
    lookup.argtypes = weighted.argtypes + [
        array(np.uint64),
        array(np.uint32),
        ctypes.c_size_t,
        i,
        ctypes.c_float,
    ]
    lookup.restype = i

    def weighted_lookup(*args):
        return lookup(*args, keys, values, len(keys), db_height, db_scale)

    return original, weighted_lookup


def rank_fallback(batch, bank):
    post, _, _, attack, died = batch.effects.T
    productive = np.where(post > bank, attack, 0)
    return int(
        np.lexsort((np.arange(len(post)), batch.board_cost, -productive, -post, died))[
            0
        ]
    )


def payable(bank):
    return bank if bank >= 4 else 0


def run(engine, rng_class, scorers, seed, config, profile):
    steps = config.steps
    weights = np.array(list(profile.values()), dtype=np.float32)
    original, weighted = scorers
    raw = piece_stream(rng_class, seed, steps + 8)
    board = np.zeros(40, dtype=np.uint16)
    draw = hold = 0
    bank = combo = -1
    counts, reasons = Counter(), Counter()
    history, timings = [], []
    died = False
    setup_span = clear_span = idle = combo_span = 0
    committed = []
    for lock in range(steps):
        started = perf_counter()
        pieces = np.r_[raw[draw], hold, raw[draw + 1 : draw + 6]].astype(np.int32)
        batch = engine.enumerate(board[None, :], pieces[None, :], [bank], [combo])
        if not len(batch.moves):
            reasons["no_executable_move"] += 1
            died = True
            break
        effects = batch.effects
        keep = np.flatnonzero((effects[:, 4] == 0) & (effects[:, 0] >= bank))
        selected = rank_fallback(batch, bank)
        reached = 0
        reason = (
            "fallback"
            if len(keep)
            else "forced_loss"
            if effects[:, 4].all()
            else "rescue"
        )
        lookup = getattr(config, "pc_lookup", None)
        if lookup is not None and not committed:
            plan = lookup.query(board, pieces, bank, combo, counts, config.pc_nodes)
            if plan is not None:
                _, _, lines, attack, _ = plan.effects.T
                credit = (
                    int(attack.sum()) + payable(plan.effects[-1, 0]) - payable(bank)
                )
                if credit - 2 * int(lines.sum()) >= config.min_pc_surplus:
                    committed = list(
                        zip(plan.moves, plan.keys, plan.effects, strict=True)
                    )
                    counts["committed_pc_plans"] += 1
        if committed:
            move, expected_keys, effect = committed.pop(0)
            matches = np.flatnonzero(np.all(batch.moves == move, axis=1))
            if (
                len(matches) != 1
                or not np.array_equal(batch.effects[matches[0]], effect)
                or not np.array_equal(batch.keys[matches[0]], expected_keys)
            ):
                raise RuntimeError(
                    "Public perfect-clear plan left its native continuation"
                )
            selected = int(matches[0])
            reason = "committed_pc"
            if not committed and batch.boards[selected].any():
                raise RuntimeError("Perfect-clear plan ended with an occupied board")
        elif len(keep) > 1 and config.depth:
            roots = np.ascontiguousarray(batch.moves[keep].ravel(), dtype=np.int32)
            scores = np.full(len(keep), -np.inf, dtype=np.float32)
            seconds = (
                -1.0
                if config.ms is None
                else config.ms / 1000 - (perf_counter() - started)
            )
            if config.ms is None or seconds > 0:
                arguments = (
                    board,
                    int(pieces[0]),
                    hold,
                    pieces[2:],
                    bank,
                    combo,
                    50,
                    roots,
                    len(keep),
                    config.depth,
                    config.width,
                    seconds,
                    scores,
                )
                reached = weighted(*arguments, weights)
                if config.check_default:
                    control = np.full_like(scores, -np.inf)
                    with_control = (*arguments[:-1], control)
                    old_depth = original(*with_control)
                    if reached != old_depth or not np.array_equal(scores, control):
                        raise RuntimeError(
                            "Default weighted path diverges from preview scorer"
                        )
                if reached:
                    selected = int(keep[int(scores.argmax())])
                    reason = "preview"
        keys = batch.keys[selected]
        timings.append((perf_counter() - started) * 1000)
        reasons[reason] += 1
        counts["depth_sum"] += reached
        counts["full_depth"] += reached == config.depth
        after = batch.boards[selected]
        move = batch.moves[selected]
        post_bank, post_combo, rows, attack, died = map(int, effects[selected])
        volume = int(BITS[after].sum())
        label, uplift, difficult = classify_productive(
            rows,
            int(move[4]),
            bank,
            post_bank,
            attack,
            volume,
        )
        counts[label] += 1
        counts["realized"] += attack
        counts["productive"] += attack if difficult else 0
        counts["breaks"] += bank >= 0 and post_bank < 0
        counts["rows"] += rows
        counts["combo_uplift"] += uplift if difficult else 0
        counts["activations"] += bank < 0 <= post_bank
        if not rows:
            idle += 1
            clear_span = combo_span = 0
        elif difficult:
            if not clear_span:
                setup_span = idle
            idle = 0
            clear_span += 1
            combo_span += uplift
            if setup_span >= 2 and clear_span >= 3 and combo_span > 0:
                counts["paid_setup_combos"] += 1
                setup_span = 0
        else:
            idle = clear_span = combo_span = 0

        if config.trajectory:
            history.append(
                dict(
                    lock=lock,
                    board=board.tolist(),
                    pieces=pieces.tolist(),
                    bank=bank,
                    combo=combo,
                    descriptor=move.tolist(),
                    keys=keys.tolist(),
                    effect=effects[selected].tolist(),
                    post_board=after.tolist(),
                    reached=reached,
                    reason=reason,
                )
            )
        draw += 1 + (hold == 0 and bool(move[0]))
        hold = int(batch.next_pieces[selected, 1])
        if raw[draw] != batch.next_pieces[selected, 0]:
            raise RuntimeError("Recorded draw advance disagrees with the native lock")
        board, bank, combo = after, post_bank, post_combo
        if died:
            break

    locks = len(timings)
    spendable = 0 if died else payable(bank)
    credit = counts["realized"] + spendable
    row = dict(
        seed=seed,
        locks=locks,
        died=bool(died),
        terminal_bank=bank,
        payable=spendable,
        realized_plus_cashable_app=credit / locks if locks else None,
        surplus_vs_twice_rows=credit - 2 * counts["rows"],
        ending_cells=int(BITS[board].sum()),
        counts=dict(counts),
        reasons=dict(reasons),
        timing_ms=dict(
            zip(
                ("median", "p95", "max"), np.percentile(timings, [50, 95, 100]).tolist()
            )
        )
        if timings
        else {},
    )
    if config.trajectory:
        row["trajectory"] = history
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--ms", type=float, help="Per-choice budget in milliseconds")
    parser.add_argument("--profile", type=parse_profile, action="append")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--check-default", action="store_true")
    parser.add_argument("--pdb", type=Path)
    parser.add_argument("--pdb-height", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--pdb-scale", type=float, default=48.0)
    parser.add_argument("--commit-pc", action="store_true")
    parser.add_argument("--pc-nodes", type=int, default=100000)
    parser.add_argument("--min-pc-surplus", type=int, default=0)
    args = parser.parse_args()
    if args.commit_pc:
        if args.pdb is None:
            parser.error("--commit-pc requires a reverse table")
        from pdb_audit import PCLookup

        args.pc_lookup = PCLookup(args.pdb, args.pdb_height)
    if (
        not 0 <= args.depth <= 5
        or not 1 <= args.width <= 128
        or min(args.steps, args.count) < 1
    ):
        parser.error("Expected a positive game cap and width, and 0–5 preview locks")
    profiles = args.profile or [("baseline", WEIGHTS)]
    if len(dict(profiles)) != len(profiles):
        parser.error("Profile names must be distinct")
    if args.ms is not None and (not np.isfinite(args.ms) or args.ms <= 0):
        parser.error("Expected a positive finite budget")
    if args.check_default and (
        args.ms is not None or any(p != WEIGHTS for _, p in profiles)
    ):
        parser.error(
            "Default parity requires the default profile and an unlimited budget"
        )
    roller, rng_class = native_modules()
    engine = roller(max_holes=50)
    scorers = native_preview(args.pdb, args.pdb_height, args.pdb_scale)
    results = {}
    for name, profile in profiles:
        episodes = []
        results[name] = dict(
            weights=profile,
            commit_pc=args.commit_pc,
            min_pc_surplus=args.min_pc_surplus,
            pdb=str(args.pdb) if args.pdb else None,
            pdb_scale=args.pdb_scale if args.pdb else 0,
            episodes=episodes,
        )
        for seed in args.seeds or range(args.seed, args.seed + args.count):
            row = run(engine, rng_class, scorers, seed, args, profile)
            episodes.append(row)
            args.output.write_text(json.dumps(results) + "\n")
            print(
                name,
                seed,
                row["locks"],
                row["realized_plus_cashable_app"],
                row["counts"].get("combo_uplift", 0),
                row["surplus_vs_twice_rows"],
                row["timing_ms"],
                flush=True,
            )


if __name__ == "__main__":
    main()
