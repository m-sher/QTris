"""Price terminal hold and combo across two empty-board cycles with known draws."""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import FULL, assert_live, landing, score, shapes_and_kicks
from retro_bellman import PIECE_UNITS, inventory_profiles
from retro_book import LOCKS, score_lock
from retro_close import load_overlay
from retro_merge import MergedBook


def endings(book, profiles, raw, hold, combo):
    """Return maximum credit and executable keys for every reachable endpoint."""
    suffix = [0] * (LOCKS + 1)
    for depth in reversed(range(LOCKS)):
        suffix[depth] = suffix[depth + 1] + PIECE_UNITS[raw[depth]]

    @cache
    def inventories(depth, held):
        supply = suffix[depth] + PIECE_UNITS[held]
        return [supply - unit for unit in PIECE_UNITS[1:] if supply & (31 * unit)]

    layer = {(book.roots[0], hold, combo): (0, ())}
    for depth, active in enumerate(raw):
        following = {}
        for (node, held, previous_combo), (credit, route) in layer.items():
            if not any(p in profiles[node] for p in inventories(depth, held)):
                continue
            for action in book.choices((node,), active, 0, held):
                assert action.consumed == 1
                bank, after_combo, attack = score_lock(
                    4, previous_combo, action.lines, action.base
                )
                new_credit = credit + attack + bank - 4
                key = (action.states[0], action.held, after_combo)
                if key not in following or following[key][0] < new_credit:
                    following[key] = new_credit, (*route, action.keys)
        layer = following
    assert all(book.done((node,)) for node, _, _ in layer)
    return {(held, c): outcome for (_, held, c), outcome in layer.items()}


def verify(raw, hold, combo, end, outcome, rules):
    credit, route = outcome
    board = [0] * 40
    bank = 4
    generated = 0
    for active, keys in zip(raw, route, strict=True):
        swap = keys[0] == 1
        kind = hold if swap else active
        if swap:
            hold = active
        pose, cells = landing(board, kind, keys[int(swap) :], rules)
        for row, col in cells:
            board[row] |= 1 << col
        lines = board.count(FULL)
        board = [0] * lines + [v for v in board if v != FULL]
        (bank, combo, attack), _, difficult = score(
            lines, pose[-1], not any(board), bank, combo
        )
        assert not lines or difficult
        assert_live(board)
        generated += attack
    assert not any(board) and (hold, combo) == end and generated + bank - 4 == credit


def census(book, profiles, sources, rules):
    for source in sources:
        data = json.loads(source.read_bytes())
        for game in data["episodes"]:
            trace = game["trajectory"]
            for start in range(1, len(trace) - 2 * LOCKS + 1):
                prev = trace[start - 1]
                bank, combo = prev["effect"][:2]
                if any(prev["board"]) or bank < 4:
                    continue
                steps = trace[start : start + 2 * LOCKS]
                hold = steps[0]["pieces_before"][1]
                assert hold and all(t["pieces_before"][1] for t in steps)
                raw = [t["pieces_before"][0] for t in steps]
                assert [raw[0], *raw[1:6]] == [
                    steps[0]["pieces_before"][0],
                    *steps[0]["pieces_before"][2:],
                ]
                first = endings(book, profiles, raw[:LOCKS], hold, combo)
                alternatives = []
                for (held, c), outcome in sorted(first.items()):
                    verify(raw[:LOCKS], hold, combo, (held, c), outcome, rules)
                    second = endings(book, profiles, raw[LOCKS:], held, c)
                    best = max(
                        second.items(), key=lambda item: item[1][0], default=None
                    )
                    if best is not None:
                        verify(raw[LOCKS:], held, c, *best, rules)
                    alternatives.append(
                        dict(
                            hold=held,
                            combo=c,
                            first=outcome[0],
                            second=best[1][0] if best else None,
                        )
                    )
                yield dict(
                    source=source.name,
                    seed=game["seed"],
                    start=start,
                    hold=hold,
                    combo=combo,
                    alternatives=alternatives,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("closure", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    blob = args.book.read_bytes()
    book = MergedBook(json.loads(blob))
    load_overlay(book, args.closure, sha256(blob).hexdigest())
    profiles = inventory_profiles(book)
    with args.output.open("x") as f:
        for row in census(book, profiles, args.sources, shapes_and_kicks()):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
