"""Audit public, multi-lock re-entry into the compiled QTris PC10 graph."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil, isfinite
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_audit import FULL, HEIGHT, PIECES, assert_live, landing, score, seed_draws
from chain_audit import shapes_and_kicks
from retro_bellman import (
    Bellman,
    Budget,
    Value,
    remaining_pieces,
    reveal_sequences,
    suffix_count,
)
from retro_book import LOCKS, payable, revealed, score_lock
from retro_merge import MergedBook, board_key, check_public_queue
from retro_warm import NativeWarm, PackedBook, load_library


COL_MASKS = 1 << np.arange(10, dtype=np.uint16)


@dataclass(frozen=True)
class Lock:
    index: int
    keys: tuple[int, ...]
    board: tuple[int, ...]
    bank: int
    combo: int
    rows: int
    attack: int
    hold: int


@dataclass(frozen=True)
class Entry:
    lock: Lock
    node: int
    direct: bool
    horizon: int
    target: int
    target_left: int
    completed: int
    profitable: int
    success_credit: int
    mass: int
    expected_advantage: float


def canonical_keys(keys):
    return tuple(int(key) for key in keys if key != 11)


class Reentry:
    """Find a publicly profitable exact suffix after an eligible first lock."""

    def __init__(self, book, native_library=None):
        self.book = book
        self.oracle = Bellman(book, profit_first=True)
        self.native = (
            NativeWarm(load_library(native_library), PackedBook(book))
            if native_library
            else None
        )
        by_board = defaultdict(list)
        for node, (depth, board) in enumerate(book.nodes):
            if board and 0 < depth < LOCKS:
                by_board[board].append(node)
        self.by_board = dict(by_board)

    def close(self):
        if self.native:
            self.native.close()

    def decide_position(self, position, indices, **options):
        """Select a caller-admitted SRS candidate on a fully known zero-pressure board."""
        obs = position.observation
        if (
            obs.pending
            or position.timed_out
            or not position.coverage_complete
            or len(position.bag_remainders) != 1
            or not position.features.known.all()
        ):
            return None, dict(rejected_public_state=True)
        return self.decide(
            pack_rows(position.features.board),
            (obs.pieces[0], *obs.pieces[2:]),
            obs.pieces[1],
            position.bag_remainders[0],
            obs.b2b,
            obs.combo,
            position_locks(position, indices),
            **options,
        )

    def value(self, node, visible, mask, hold, bank, combo, target, budget):
        budget.check()
        if (
            self.native
            and hold
            and bank >= 4
            and len(visible) == 6
            and combo <= 90
            and target <= 63
        ):
            remaining = budget.nodes - budget.computed
            if remaining < 1:
                raise TimeoutError("Shared re-entry node budget")
            action, report = self.native.decide(
                (node,),
                visible,
                mask,
                hold,
                combo,
                target,
                nodes=remaining,
                deadline=budget.deadline,
                fallback_rate=0,
            )
            budget.computed += report.get("computed", 0)
            budget.cache_hits += report.get("cache_hits", 0)
            if report["stopped"]:
                raise TimeoutError(report["stopped"])
            complete = report["completed_suffixes"]
            return (
                action,
                Value(
                    complete,
                    round((report["conditional_credit"] or 0) * complete),
                    report["target_suffixes"],
                ),
                report["attempted_credit"],
                report["attempted_locks"],
            )
        result = self.oracle._solve(
            node, visible, mask, hold, bank, combo, target, budget
        )
        return (
            result.action,
            result.value,
            result.attempted_credit,
            result.attempted_locks,
        )

    def decide(
        self,
        board,
        visible,
        hold,
        remainder,
        bank,
        combo,
        locks,
        *,
        deadline,
        nodes=20_000,
        rate=1.2,
        stock_rate=0.2,
        min_probability=1.0,
        horizon_cap=LOCKS,
        include_empty=False,
    ):
        """Return a proven first lock from the caller's exact live-keep options."""
        began = perf_counter()
        budget = Budget(nodes, deadline)
        counter = Counter()
        first = board_key(tuple(map(int, board)))
        stock = sum(row.bit_count() for row in first)
        direct_nodes = self.by_board.get(first, ()) if first else self.book.roots
        counter["root_indexed"] = bool(direct_nodes and first)
        best = None
        if not first and not include_empty:
            return None, dict(counter, milliseconds=0.0)
        check_public_queue(visible, remainder, hold)
        known = {}
        try:
            for node in direct_nodes:
                for action in self.book.choices((node,), visible[0], visible[1], hold):
                    expected = score_lock(bank, combo, action.lines, action.base)
                    signature = (
                        action.board,
                        action.keys[0] == 1,
                        action.lines,
                        expected,
                    )
                    known.setdefault(signature, set()).add(action.states[0])
            for lock in locks:
                budget.check()
                after = lock.board
                if lock.bank < bank or not after:
                    continue
                is_hold = lock.keys[0] == 1
                consumed = 1 + int(is_hold and not hold)
                if lock.hold != (visible[0] if is_hold else hold):
                    raise ValueError("First lock and public hold disagree")
                tail = visible[consumed:]
                gain = lock.attack + payable(lock.bank) - payable(bank)
                for node in self.by_board.get(after, ()):
                    depth = self.book.nodes[node][0]
                    horizon = 1 + LOCKS - depth
                    if horizon > horizon_cap:
                        continue
                    direct = node in known.get(
                        (
                            after,
                            is_hold,
                            lock.rows,
                            (lock.bank, lock.combo, lock.attack),
                        ),
                        (),
                    )
                    counter["direct_edges" if direct else "off_book_edges"] += 1
                    needed = remaining_pieces(depth, lock.hold)
                    reveal = min(consumed, max(0, needed - len(tail)))
                    worlds = suffix_count(remainder, max(0, needed - len(tail)))
                    target = ceil(rate * horizon + stock_rate * stock - 1e-9)
                    value = Value()
                    earned, steps = gain * worlds, worlds
                    for new_pieces, mask in reveal_sequences(remainder, reveal):
                        queue = (*tail, *new_pieces)
                        _, result, attempted_credit, attempted_locks = self.value(
                            node,
                            queue,
                            mask,
                            lock.hold,
                            lock.bank,
                            lock.combo,
                            target - gain,
                            budget,
                        )
                        value = Value(
                            value.completed + result.completed,
                            value.credit + result.credit + gain * result.completed,
                            value.targeted + result.targeted,
                        )
                        earned += attempted_credit
                        steps += attempted_locks
                    if not 0 <= value.targeted <= value.completed <= worlds:
                        raise RuntimeError("Invalid re-entry probability mass")
                    if value.completed:
                        counter["causal_completion_edges"] += 1
                    probability = value.targeted / worlds
                    advantage = (earned - rate * steps) / worlds - stock_rate * stock
                    if probability < min_probability or advantage < -1e-9:
                        continue
                    candidate = Entry(
                        lock,
                        node,
                        direct,
                        horizon,
                        target,
                        target - gain,
                        value.completed,
                        value.targeted,
                        value.credit,
                        worlds,
                        advantage,
                    )
                    order = (
                        probability,
                        advantage,
                        -horizon,
                        -len(lock.keys),
                        tuple(-key for key in lock.keys),
                    )
                    if best is None or order > best[0]:
                        best = order, candidate
        except TimeoutError:
            counter["limited"] = 1
        return (best[1] if best and not counter["limited"] else None), dict(
            counter,
            computed=budget.computed,
            cache_hits=budget.cache_hits,
            milliseconds=(perf_counter() - began) * 1000,
        )

    def follow(
        self,
        node,
        visible,
        hold,
        remainder,
        bank,
        combo,
        target,
        *,
        deadline,
        nodes=20_000,
    ):
        check_public_queue(visible, remainder, hold)
        action, value, _, _ = self.value(
            node, visible, remainder, hold, bank, combo, target, Budget(nodes, deadline)
        )
        return action if value.completed else None


def load_rollout():
    path = (
        Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv/CSurvivalRollout.py"
    )
    name = "_qtris_reentry_rollout"
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.CSurvivalRollout()


def pack_rows(board):
    return tuple(map(int, (board * COL_MASKS).sum(axis=-1, dtype=np.uint16)))


def position_locks(position, indices):
    for index in indices:
        candidate = position.candidates[index]
        if (
            not candidate.is_keep
            or candidate.possibly_dies
            or not candidate.after.known.all()
            or candidate.b2b_bounds[0] != candidate.b2b_bounds[1]
            or candidate.attack_bounds[0] != candidate.attack_bounds[1]
        ):
            continue
        scalars = candidate.after.scalars
        if scalars[5] != scalars[6]:
            continue
        yield Lock(
            index,
            canonical_keys(candidate.keys),
            board_key(pack_rows(candidate.after.board)),
            candidate.b2b_bounds[0],
            int(scalars[1]),
            int(scalars[5]),
            int(candidate.attack_bounds[0]),
            int(candidate.after.pieces[1]),
        )


def candidates(batch, row, bank):
    start, end = batch.offsets[row : row + 2]
    for index in range(start, end):
        after, combo, lines, attack, died = map(int, batch.effects[index])
        if not died and after >= bank:
            yield Lock(
                index,
                canonical_keys(batch.keys[index]),
                board_key(tuple(map(int, batch.boards[index]))),
                after,
                combo,
                lines,
                attack,
                int(batch.next_pieces[index, 1]),
            )


def current_pieces(raw, cursor, hold):
    return raw[cursor], hold, *raw[cursor + 1 : cursor + 6]


def play_suffix(planner, entry, raw, draw, hand, mask, bank, combo, board, args, rules):
    earned = rows = steps = 0
    node, target = entry.node, entry.target
    keys = entry.lock.keys
    path = []
    initial = bank
    while keys:
        swap = keys[0] == 1
        kind = (hand or raw[draw + 1]) if swap else raw[draw]
        consumed = 1 + int(swap and not hand)
        next_hand = raw[draw] if swap else hand
        descriptor, cells = landing(board, kind, keys[int(swap) :], rules)
        masks = list(board)
        for y, x in cells:
            masks[y] |= 1 << x
        kept = [row for row in masks if row != FULL]
        lines = HEIGHT - len(kept)
        board = (0,) * lines + tuple(kept)
        assert_live(board)
        (after, combo, attack), _, _ = score(
            lines, descriptor[-1], bool(lines and not any(board)), bank, combo
        )
        gain = attack + payable(after) - payable(bank)
        if after < bank or board_key(board) != planner.book.nodes[node][1]:
            raise RuntimeError(
                "Alternate public continuation failed independent replay"
            )
        if not steps and (after, combo, attack, lines, next_hand) != (
            entry.lock.bank,
            entry.lock.combo,
            entry.lock.attack,
            entry.lock.rows,
            entry.lock.hold,
        ):
            raise RuntimeError("Alternate first lock differs from exact root simulator")
        path.append(
            dict(keys=keys, attack=attack, bank=after, combo=combo, board=board)
        )
        target -= gain
        earned += attack
        rows += lines
        steps += 1
        mask = revealed(mask, raw[draw + 6 : draw + 6 + consumed])
        draw += consumed
        hand, bank = next_hand, after
        if planner.book.done((node,)):
            break
        try:
            action = planner.follow(
                node,
                raw[draw : draw + 6],
                hand,
                mask,
                bank,
                combo,
                target,
                deadline=perf_counter() + args.ms / 1000,
                nodes=args.nodes,
            )
        except TimeoutError:
            break
        if action is None:
            break
        node, keys = action.states[0], action.keys
    return dict(
        completed=planner.book.done((node,)),
        locks=steps,
        rows=rows,
        path=path,
        gross=earned,
        credit=earned + payable(bank) - payable(initial),
        board_stock=sum(row.bit_count() for row in board),
        hold=hand,
    )


def episodes(source, limit):
    if source.suffix == ".jsonl":
        _, *games = map(json.loads, source.read_bytes().splitlines())
        for game in games[:limit]:
            trajectory = (
                dict(keys=step["keys"], board=step["after"], effect=step["effect"])
                for segment in game["segments"]
                for step in segment["steps"]
            )
            yield game["seed"], list(trajectory)
    else:
        for game in json.loads(source.read_bytes())["episodes"][:limit]:
            yield game["seed"], game["trajectory"]


def evaluate(planner, rollout, source, args):
    counts = Counter()
    decisions = []
    rules = shapes_and_kicks()
    for seed, trace in episodes(source, args.games):
        raw = tuple(map(PIECES.index, seed_draws(seed, len(trace) + 20)))
        mask = revealed(0, raw[:6])
        draw = hold = 0
        boards, supply, banks, combos, cursors = [], [], [], [], []
        board = (0,) * HEIGHT
        bank = combo = -1
        for event in trace:
            boards.append(board)
            pieces = current_pieces(raw, draw, hold)
            if "pieces_before" in event and pieces != tuple(event["pieces_before"]):
                raise RuntimeError(
                    f"Saved queue differs from first-party reset for seed {seed}"
                )
            supply.append(pieces)
            banks.append(bank)
            combos.append(combo)
            cursors.append((draw, mask))
            swap = event["keys"][0] == 1
            consumed = 1 + int(swap and not hold)
            mask = revealed(mask, raw[draw + 6 : draw + 6 + consumed])
            draw += consumed
            hold = pieces[0] if swap else hold
            board = tuple(event["board"])
            bank, combo, *_ = event["effect"]
        batch = rollout.enumerate(boards, supply, banks, combos)
        for i, (board, pieces, bank, combo, (draw, mask)) in enumerate(
            zip(boards, supply, banks, combos, cursors, strict=True)
        ):
            if (
                args.decision_reason
                and trace[i].get("decision_reason") != args.decision_reason
            ):
                continue
            counts["positions"] += 1
            counts["empty_positions"] += not any(board)
            counts["indexed_nonempty"] += bool(planner.by_board.get(board_key(board)))
            began = perf_counter()
            entry, detail = planner.decide(
                board,
                (pieces[0], *pieces[2:]),
                pieces[1],
                mask,
                bank,
                combo,
                candidates(batch, i, bank),
                deadline=began + args.ms / 1000,
                nodes=args.nodes,
                rate=args.rate,
                stock_rate=args.stock_rate,
                min_probability=args.probability,
                horizon_cap=min(len(trace) - i, LOCKS),
                include_empty=args.include_empty,
            )
            counts["positions_with_edges"] += bool(
                detail.get("direct_edges") or detail.get("off_book_edges")
            )
            counts["positions_with_causal_completion"] += bool(
                detail.get("causal_completion_edges")
            )
            counts["limits"] += detail.get("limited", 0)
            counts["positions_with_direct_edges"] += bool(detail.get("direct_edges"))
            counts["positions_with_off_book_edges"] += bool(
                detail.get("off_book_edges")
            )
            counts["max_microseconds"] = max(
                counts["max_microseconds"], round(1000 * detail["milliseconds"])
            )
            if entry is None:
                continue
            outcome = play_suffix(
                planner,
                entry,
                raw,
                draw,
                pieces[1],
                mask,
                bank,
                combo,
                board,
                args,
                rules,
            )
            horizon = outcome["locks"]
            baseline = trace[i : i + horizon]
            gross = sum(step["effect"][3] for step in baseline)
            base_credit = gross + payable(baseline[-1]["effect"][0]) - payable(bank)
            base_stock = sum(row.bit_count() for row in baseline[-1]["board"])
            counts["admissions"] += 1
            counts["direct_admissions" if entry.direct else "off_book_admissions"] += 1
            counts["first_key_changes"] += entry.lock.keys != canonical_keys(
                trace[i]["keys"]
            )
            if "pieces_after" in trace[i]:
                recorded_hold = trace[i]["pieces_after"][1]
            else:
                recorded_hold = pieces[0] if trace[i]["keys"][0] == 1 else pieces[1]
            counts["first_outcome_changes"] += (
                entry.lock.board != board_key(tuple(trace[i]["board"]))
                or (
                    entry.lock.bank,
                    entry.lock.combo,
                    entry.lock.rows,
                    entry.lock.attack,
                )
                != tuple(trace[i]["effect"][:4])
                or entry.lock.hold != recorded_hold
            )
            counts["completed"] += outcome["completed"]
            counts["profitable"] += (
                outcome["completed"] and outcome["credit"] >= entry.target
            )
            stock_delta = outcome["board_stock"] - base_stock
            credit_delta = outcome["credit"] - base_credit
            counts["equal_stock_credit_gains"] += not stock_delta and credit_delta > 0
            counts["credit_gains_after_three_per_row"] += (
                credit_delta + 0.3 * stock_delta > 1e-9
            )
            decisions.append(
                dict(
                    seed=seed,
                    lock=i + 1,
                    origin_stock=sum(row.bit_count() for row in board),
                    original_first_keys=canonical_keys(trace[i]["keys"]),
                    entry=asdict(entry),
                    alternate=outcome,
                    baseline_credit=base_credit,
                    baseline_stock=base_stock,
                    delta_credit=credit_delta,
                    delta_net_after_stock=credit_delta + 0.2 * stock_delta,
                    delta_credit_charge_three_per_row=credit_delta + 0.3 * stock_delta,
                )
            )
    return dict(counts=counts, decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--closure", type=Path)
    parser.add_argument("--transforms", type=Path)
    parser.add_argument("--decision-reason")
    parser.add_argument("--stock-rate", type=float, default=0.2)
    parser.add_argument("--games", type=int)
    parser.add_argument("--ms", type=float, default=15)
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--rate", type=float, default=1.2)
    parser.add_argument("--probability", type=float, default=1)
    parser.add_argument("--include-empty", action="store_true")
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 0 < args.probability <= 1
        or not isfinite(args.ms)
        or not isfinite(args.rate)
        or args.nodes <= 0
        or args.ms <= 0
        or args.rate <= 0
    ):
        parser.error("Expected a fresh output, positive limits, and valid probability")
    source = args.book.read_bytes()
    book = MergedBook(json.loads(source))
    if args.transforms and not args.closure:
        parser.error("--transforms requires --closure")
    if not isfinite(args.stock_rate) or args.stock_rate < 0:
        parser.error("--stock-rate must be finite and nonnegative")
    if args.closure:
        from retro_close import load_overlay

        load_overlay(book, args.closure, sha256(source).hexdigest())
    if args.transforms:
        from retro_transforms import load_transforms

        load_transforms(
            book,
            args.transforms,
            sha256(source).hexdigest(),
            sha256(args.closure.read_bytes()).hexdigest(),
        )
    planner = Reentry(book, args.library)
    rollout = load_rollout()
    try:
        reports = {}
        for path in args.inputs:
            reports[str(path)] = result = evaluate(planner, rollout, path, args)
            print(path, json.dumps(result["counts"]), flush=True)
    finally:
        planner.close()
    with args.output.open("x") as output:
        json.dump(
            dict(
                method=__doc__,
                book_sha256=sha256(source).hexdigest(),
                closure_sha256=sha256(args.closure.read_bytes()).hexdigest()
                if args.closure
                else None,
                transforms_sha256=sha256(args.transforms.read_bytes()).hexdigest()
                if args.transforms
                else None,
                decision_reason=args.decision_reason,
                stock_rate=args.stock_rate,
                rate=args.rate,
                probability=args.probability,
                budget_ms=args.ms,
                node_budget=args.nodes,
                include_empty=args.include_empty,
                inputs=reports,
            ),
            output,
            separators=(",", ":"),
        )
        output.write("\n")


if __name__ == "__main__":
    main()
