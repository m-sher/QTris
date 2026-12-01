"""Guide exact repair certificates through executable terminal burst geometry."""

from collections import defaultdict
from functools import cache
import gzip
import json
from time import perf_counter

import numpy as np

from chain_audit import shapes_and_kicks
from column_pc_repair import RepairStep
from mcts_pc_options import lock_keys
from terminal_burst_covers import CoverCounter, UNIT, high_words
from terminal_tsd_pc2 import pack, tiles


@cache
def terminal_words(raw, hold):
    if not raw:
        return {()}
    piece, tail = raw[0], raw[1:]
    return {(piece, *word) for word in terminal_words(tail, hold)} | {
        (hold, *word) for word in terminal_words(tail, piece)
    }


@cache
def stocks_by_word(raw, hold):
    build = {(hold, 0)}
    for active in raw[:3]:
        build = {(hand, inv + UNIT[active]) for hand, inv in build} | {
            (active, inv + UNIT[hand]) for hand, inv in build
        }
    stocks = defaultdict(set)
    for hand, inv in build:
        for word in terminal_words(raw[3:], hand):
            stocks[word].add(inv)
    return stocks


class TerminalRank:
    def __init__(self, atlas_path, covers_path):
        atlas = json.loads(gzip.decompress(atlas_path.read_bytes()))
        edges = {tuple(row["lines"]): row["actions"] for row in atlas["arcs"]}
        index = defaultdict(list)
        for board, words in high_words((1, 1, 2), edges).items():
            for word, credit in words.items():
                index[word].append((board, credit))
        self.words = {
            word: tuple(
                np.array(values, np.uint64) for values in zip(*rows, strict=True)
            )
            for word, rows in index.items()
        }
        self.covers = CoverCounter(covers_path, tiles(shapes_and_kicks()[0]))

    def pairs(self, root, candidates, draws, options, by_world, grades, stop):
        if any(root.board[:-4]) or sum(row.bit_count() for row in root.board) != 12:
            return []
        prefix = pack(root.board)
        ranked = sorted(range(len(candidates)), key=grades.__getitem__)
        groups = defaultdict(list)
        for i in ranked:
            step = candidates[i]
            if not step.lines and not any(step.board[:-4]) and options[i]:
                groups[step.hold].append((i, pack(step.board)))

        @cache
        def stock(delta):
            n = self.covers.count(delta)
            return self.covers.stocks(delta, n) if n else set()

        matches = []
        for w in by_world:
            visible = (*root.pieces[2:], draws[w])
            for hand, entries in groups.items():
                if perf_counter() >= stop:
                    return matches
                allowed = [(i, mask) for i, mask in entries if w in options[i]]
                if not allowed:
                    continue
                targets = defaultdict(set)
                for word, inv in stocks_by_word(visible, hand).items():
                    heights = self.words.get(word)
                    if heights is None:
                        continue
                    boards, score = heights
                    chosen = ((boards & prefix) == prefix) & (
                        score >= max(0, 12 - root.sunk)
                    )
                    for mask in boards[chosen].tolist():
                        targets[mask].update(inv)
                for i, board in allowed:
                    if perf_counter() >= stop:
                        return matches
                    viable = tuple(
                        mask
                        for mask, inv in targets.items()
                        if mask & board == board
                        and not stock(mask ^ board).isdisjoint(inv)
                    )
                    if viable:
                        matches.append((i, w, viable))
        return matches

    def route(self, first, target, raw, root, engine, solver, deadline):
        @cache
        def follow(board, hold, depth):
            if perf_counter() >= deadline:
                return None
            if depth == 3:
                assert pack(board) == target
                result = solver.solve(
                    board,
                    raw[3:],
                    hold,
                    first.bank,
                    -1,
                    locks=3,
                    deadline=min(deadline, perf_counter() + 0.006),
                    min_credit=max(0, 12 - root.sunk),
                )
                return (
                    (result.plan.steps, root.sunk + result.plan.credit)
                    if result.plan
                    else None
                )
            active = raw[depth]
            preview = raw[depth + 1 :]
            supply = (active, hold, *preview, *((1,) * (5 - len(preview))))
            arcs = engine.enumerate([board], [supply], [first.bank], [-1])
            for j in range(arcs.offsets[-1]):
                bank, combo, lines, attack, died = map(int, arcs.effects[j])
                if died or lines or bank != first.bank:
                    continue
                after = tuple(map(int, arcs.boards[j]))
                if any(after[:-4]) or pack(after) & ~target:
                    continue
                hand = int(arcs.next_pieces[j, 1])
                result = follow(after, hand, depth + 1)
                if result is not None:
                    steps, credit = result
                    assert not attack and combo == -1
                    keys = tuple(lock_keys(arcs.keys[j].tolist()))
                    return (
                        RepairStep(keys, after, hand, bank, combo, lines, attack),
                        *steps,
                    ), credit
            return None

        answer = follow(first.board, first.hold, 0)
        if answer is None or perf_counter() >= deadline:
            return None
        steps, credit = answer
        return (first, *steps), credit
