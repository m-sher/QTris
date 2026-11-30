"""Find and retain exact public setup paths that earn positive combo attack."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_preview import WEIGHTS, native_preview, payable, rank_fallback
from offline_frontier import BITS, classify_productive, native_modules


@dataclass(frozen=True)
class Lock:
    move: tuple[int, ...]
    keys: tuple[int, ...]
    effects: tuple[int, ...]
    board: np.ndarray
    draw: int
    hold: int


@dataclass(frozen=True)
class Plan:
    locks: tuple[Lock, ...]
    setup: int = 0
    clears: int = 0
    attack: int = 0
    uplift: int = 0

    @property
    def after(self):
        return self.locks[-1]


def visible_pieces(stream, draw, hold):
    if draw + (hold == 0) >= len(stream):
        raise ValueError("A paid setup attempted to use an unrevealed piece")
    preview = stream[draw + 1 : draw + 6]
    return [stream[draw], hold, *preview, *([1] * (5 - len(preview)))]


def select_lock(batch, i, draw, hold, active):
    move = tuple(map(int, batch.moves[i]))
    return Lock(
        move,
        tuple(map(int, batch.keys[i])),
        tuple(map(int, batch.effects[i])),
        batch.boards[i].copy(),
        draw + 1 + (move[0] and hold == 0),
        active if move[0] else hold,
    )


def credit(plan, opening_bank, opening_cells):
    ending_cells = int(BITS[plan.after.board].sum())
    debt = max(opening_cells - ending_cells, 0)
    amount = plan.attack + payable(plan.after.effects[0]) - payable(opening_bank)
    return amount / (len(plan.locks) + debt / 4)


def board_risk(board):
    occupied = np.flatnonzero(board)
    return 40 - int(occupied[0]) if len(occupied) else 0


def best_setup_plan(
    engine,
    board,
    pieces,
    bank,
    combo,
    *,
    width=24,
    depth=5,
    min_app=1.2,
    max_end_height=12,
    deadline=None,
):
    """Find a live exact sequence of nonclears followed by paying B2B clears."""
    if not 4 <= depth <= 5 or width < 1:
        raise ValueError("Expected 4–5 public locks and a positive width")
    opening_cells = int(BITS[board].sum())
    if bank < 0 or opening_cells + 4 * depth < 30:
        return None
    stream = np.asarray([pieces[0], *pieces[2:]])
    initial = Lock((), (), (bank, combo, 0, 0, 0), board, 0, int(pieces[1]))
    frontier = [Plan((initial,))]
    best = None
    best_order = None
    for ply in range(depth):
        if deadline is not None and perf_counter() >= deadline:
            return None
        active = [path.after for path in frontier]
        queues = [visible_pieces(stream, lock.draw, lock.hold) for lock in active]
        batch = engine.enumerate(
            [lock.board for lock in active],
            queues,
            [lock.effects[0] for lock in active],
            [lock.effects[1] for lock in active],
        )
        candidates = []
        remaining = depth - 1 - ply
        for p, parent in enumerate(frontier):
            if deadline is not None and perf_counter() >= deadline:
                return None
            first, end = batch.offsets[p : p + 2]
            prior = parent.after
            for i in range(first, end):
                next_bank, _, lines, attack, died = map(int, batch.effects[i])
                if died or next_bank < prior.effects[0]:
                    continue
                if lines == 0:
                    if parent.clears or parent.setup >= depth - 3:
                        continue
                elif ply == 0 or next_bank <= prior.effects[0]:
                    continue
                new_clears = parent.clears + bool(lines)
                if new_clears + remaining < 3:
                    continue
                volume = int(BITS[batch.boards[i]].sum())
                if volume + 4 * remaining < 10 * max(3 - new_clears, 0):
                    continue
                _, uplift, _ = classify_productive(
                    lines,
                    int(batch.moves[i, 4]),
                    prior.effects[0],
                    next_bank,
                    attack,
                    volume,
                )
                lock = select_lock(batch, i, prior.draw, prior.hold, queues[p][0])
                path = Plan(
                    (*parent.locks, lock),
                    parent.setup + (lines == 0),
                    new_clears,
                    parent.attack + attack,
                    parent.uplift + uplift,
                )
                if path.clears >= 3 and path.uplift > 0:
                    played = Plan(
                        path.locks[1:],
                        path.setup,
                        path.clears,
                        path.attack,
                        path.uplift,
                    )
                    rate = credit(played, bank, opening_cells)
                    height = board_risk(lock.board)
                    quality = (rate, path.uplift, -height)
                    if (
                        rate >= min_app
                        and height <= max_end_height
                        and (best_order is None or quality > best_order)
                    ):
                        best, best_order = played, quality
                if remaining:
                    credit_so_far = path.attack + payable(next_bank) - payable(bank)
                    score = credit_so_far + path.uplift - 0.04 * batch.board_cost[i]
                    candidates.append((score, path))

        if not candidates:
            break
        ranked = sorted(candidates, reverse=True, key=lambda row: row[0])
        frontier = []
        seen, quota = set(), set()
        reserve = []
        for _, path in ranked:
            leaf = path.after
            key = (
                leaf.board.tobytes(),
                leaf.hold,
                leaf.draw,
                leaf.effects[:2],
                path.setup,
                path.clears,
            )
            if key in seen:
                continue
            seen.add(key)
            bucket = path.setup, path.clears, leaf.hold
            if bucket in quota:
                reserve.append(path)
            else:
                frontier.append(path)
                quota.add(bucket)
        frontier = (frontier + reserve)[:width]
    return best


def planned_action(batch, lock):
    """Match a committed suffix action to the current native executable set."""
    found = np.flatnonzero(
        np.all(batch.moves == lock.move, axis=1)
        & np.all(batch.keys == lock.keys, axis=1)
        & np.all(batch.effects == lock.effects, axis=1)
        & np.all(batch.boards == lock.board, axis=1)
    )
    return int(found[0]) if len(found) == 1 else None


class PaidComboOverride:
    """Override an immediate clear only with a complete proved setup and payout."""

    def __init__(self, width=24, depth=5, min_app=1.2, max_plans=None):
        self.width = width
        self.depth = depth
        self.min_app = min_app
        self.max_plans = max_plans
        self.remaining = ()
        self.stream = ()
        self.prior = None
        self.counts = Counter()

    def select(
        self,
        engine,
        batch,
        board,
        pieces,
        bank,
        combo,
        baseline,
        *,
        locks_left=None,
        deadline=None,
    ):
        if self.remaining:
            known = self.stream[self.prior.draw :]
            visible = (int(pieces[0]), *map(int, pieces[2:]))
            same_public = (
                visible[: len(known)] == known
                and pieces[1] == self.prior.hold
                and (bank, combo) == self.prior.effects[:2]
                and np.array_equal(board, self.prior.board)
            )
            candidate = (
                planned_action(batch, self.remaining[0]) if same_public else None
            )
            if (
                candidate is not None
                and not batch.effects[candidate, 4]
                and batch.effects[candidate, 0] >= bank
            ):
                self.prior = self.remaining[0]
                self.remaining = self.remaining[1:]
                if not self.remaining:
                    self.counts["completed"] += 1
                return candidate, "paid_combo_suffix"
            self.counts["lost_public_match"] += 1
            self.remaining = ()
        post_bank, _, lines, _, died = batch.effects[baseline]
        if not lines or died or post_bank <= bank:
            return baseline, None
        depth = self.depth if locks_left is None else min(self.depth, locks_left)
        if depth < 4:
            self.counts["skipped_at_game_cap"] += 1
            return baseline, None
        if self.max_plans is not None and self.counts["started"] >= self.max_plans:
            self.counts["skipped_plan_limit"] += 1
            return baseline, None
        self.counts["queries"] += 1
        plan = best_setup_plan(
            engine,
            board,
            pieces,
            bank,
            combo,
            width=self.width,
            depth=depth,
            min_app=self.min_app,
            deadline=deadline,
        )
        if deadline is not None and perf_counter() >= deadline:
            self.counts["queries_over_budget"] += 1
            return baseline, None
        if plan is None:
            return baseline, None
        first = planned_action(batch, plan.locks[0])
        if first is None or batch.effects[first, 4] or batch.effects[first, 0] < bank:
            self.counts["lost_public_match"] += 1
            return baseline, None
        self.stream = (int(pieces[0]), *map(int, pieces[2:]))
        self.prior = plan.locks[0]
        self.remaining = plan.locks[1:]
        self.counts["started"] += 1
        self.counts["planned_uplift"] += plan.uplift
        return first, "paid_combo_setup"


def encode_plan(plan, bank, board):
    if plan is None:
        return None
    return dict(
        setup=plan.setup,
        clears=plan.clears,
        uplift=plan.uplift,
        attack=plan.attack,
        debt_adjusted_app=credit(plan, bank, int(BITS[board].sum())),
        locks=[
            dict(
                move=lock.move,
                keys=lock.keys,
                effects=lock.effects,
                board=lock.board.tolist(),
                draw=lock.draw,
                hold=lock.hold,
            )
            for lock in plan.locks
        ],
    )


def baseline(engine, scorer, board, pieces, bank, combo, depth, width, target):
    batch = engine.enumerate([board], [pieces], [bank], [combo])
    eligible = np.flatnonzero(
        (batch.effects[:, 4] == 0) & (batch.effects[:, 0] >= bank)
    )
    if not len(eligible):
        return dict(depth=depth, selectable=False)
    scores = np.full(len(eligible), -np.inf, dtype=np.float32)
    pieces = np.ascontiguousarray(pieces, dtype=np.int32)
    reached = scorer(
        board,
        int(pieces[0]),
        int(pieces[1]),
        pieces[2:],
        bank,
        combo,
        50,
        np.ascontiguousarray(batch.moves[eligible].ravel(), dtype=np.int32),
        len(eligible),
        depth,
        width,
        -1,
        scores,
        np.asarray(list(WEIGHTS.values()), dtype=np.float32),
    )
    selected = int(eligible[scores.argmax()]) if reached else rank_fallback(batch, bank)
    wanted = np.flatnonzero(np.all(batch.moves[eligible] == target, axis=1))
    rank = None
    if reached and len(wanted) == 1 and scores[wanted[0]] > -1e19:
        rank = int(1 + (scores > scores[wanted[0]]).sum())
    return dict(
        depth=depth,
        reached=reached,
        move=batch.moves[selected].tolist(),
        clears=int(batch.effects[selected, 2]),
        target_rank=rank,
    )


def audit(args):
    roller, _ = native_modules()
    engine = roller(max_holes=50)
    _, scorer = native_preview()
    rows = []
    with np.load(args.roots, allow_pickle=False) as roots:
        for i, board in enumerate(roots["boards"][: args.limit]):
            pieces = np.r_[roots["active"][i], roots["hold"][i], roots["preview"][i]]
            bank, combo = int(roots["b2b"][i]), int(roots["combo"][i])
            started = perf_counter()
            plan = best_setup_plan(
                engine,
                board,
                pieces,
                bank,
                combo,
                width=args.width,
                depth=args.depth,
                min_app=args.min_app,
            )
            duration = 1000 * (perf_counter() - started)
            target = plan.locks[0].move if plan is not None else roots["suggested"][i]
            rows.append(
                dict(
                    archive_row=int(roots["archive_row"][i]),
                    kind=int(roots["kind"][i]),
                    prefix=int(roots["prefix_index"][i]),
                    query_ms=duration,
                    plan=encode_plan(plan, bank, board),
                    previews=[
                        baseline(
                            engine,
                            scorer,
                            board,
                            pieces,
                            bank,
                            combo,
                            depth,
                            args.width,
                            target,
                        )
                        for depth in (3, args.depth)
                    ],
                )
            )
    report = dict(
        sampled=len(rows),
        witnessed=sum(row["plan"] is not None for row in rows),
        direct_clear_overrides=sum(
            row["plan"] is not None and row["previews"][-1].get("clears", 0) > 0
            for row in rows
        ),
        width=args.width,
        depth=args.depth,
        min_debt_adjusted_app=args.min_app,
        roots=rows,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print({k: v for k, v in report.items() if k != "roots"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--depth", type=int, choices=[4, 5], default=5)
    parser.add_argument("--min-app", type=float, default=1.2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.width <= 128 or not 0 <= args.min_app < np.inf:
        parser.error("Expected width 1–128 and a finite nonnegative APP floor")
    audit(args)


if __name__ == "__main__":
    main()
