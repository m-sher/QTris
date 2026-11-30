"""Check saved empty-board chains with pure key replay and an integer score ledger."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
from math import log1p
from pathlib import Path
import sys
from types import ModuleType


PIECES = "?IJLOSTZ"
FULL = (1 << 10) - 1
HEIGHT = 40
ROTATE = {6: 1, 7: -1, 8: 2}
SHIFT = {
    2: (0, -1, 1),
    3: (0, 1, 1),
    4: (0, -1, 10),
    5: (0, 1, 10),
    9: (1, 0, HEIGHT),
    10: (1, 0, HEIGHT),
}


def shapes_and_kicks():
    name = "_qtris_chain_audit_rules"
    pkg = ModuleType(name)
    pkg.__path__ = [str(Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv")]
    sys.modules[name] = pkg
    rules = import_module(f"{name}.RotationSystem").RotationSystem()
    shapes = {
        piece.value: tuple(
            tuple(tuple(map(int, cell)) for cell in rotation)
            for rotation in orientations
        )
        for piece, orientations in rules.orientations.items()
    }
    return shapes, rules.kicks, rules.i_kicks


def seed_draws(seed, count):
    modulus = 2147483647
    state = seed % modulus or modulus - 1
    draws = []
    while len(draws) < count:
        bag = list("ZLOSIJT")
        for top in range(6, 0, -1):
            state = 16807 * state % modulus
            index = (state - 1) * (top + 1) // (modulus - 1)
            bag[top], bag[index] = bag[index], bag[top]
        draws.extend(bag)
    return "".join(draws[:count])


def blocked(board, row, col):
    return not (0 <= row < HEIGHT and 0 <= col < 10) or bool(board[row] & (1 << col))


def landing(board, kind, keys, rules):
    shapes, kicks, i_kicks = rules
    row, col, rot = 17, 3, 0
    rotated = False
    kick = 0

    def fits(r, c, orient):
        return all(not blocked(board, r + y, c + x) for y, x in shapes[kind][orient])

    assert fits(row, col, rot), "Blocked spawn before the lock"
    for key in keys:
        if key in ROTATE:
            orient = (rot + ROTATE[key]) % 4
            table = i_kicks if kind == 1 else kicks
            rotated = False
            for dy, dx in ((0, 0), *table[rot, orient]):
                candidate_y, candidate_x = row + int(dy), col + int(dx)
                if fits(candidate_y, candidate_x, orient):
                    row, col, rot = candidate_y, candidate_x, orient
                    kick = abs(int(dy)) + abs(int(dx))
                    rotated = True
                    break
            continue
        dy, dx, steps = SHIFT[key]
        moved = False
        for _ in range(steps):
            if not fits(row + dy, col + dx, rot):
                break
            row += dy
            col += dx
            moved = True
        if moved:
            rotated = False
        if moved or key != 10:
            kick = 0

    spin = 0
    if rotated and kind == 6:
        corners = [
            blocked(board, row + y, col + x)
            for y, x in ((0, 0), (0, 2), (2, 2), (2, 0))
        ]
        front = corners[rot] + corners[(rot + 1) % 4]
        back = sum(corners) - front
        if front == 2 and back:
            spin = 2
        elif front == 1 and back == 2:
            spin = 2 if kick > 2 else 1
    elif rotated and all(
        not fits(row + dy, col + dx, rot)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
    ):
        spin = 3
    shape = shapes[kind][rot]
    assert not fits(row + 1, col, rot), "Hard drop ended above a free cell"
    return (rot, col + min(x for _, x in shape), row, spin), [
        (row + y, col + x) for y, x in shape
    ]


def payable(bank):
    return bank if bank >= 4 else 0


def score(clears, spin, pc, bank, combo):
    if not clears:
        return (bank, -1, 0), 0, False
    difficult = bool(spin or clears == 4 or pc)
    table = (0, 0, 1, 2, 4)
    if spin == 2:
        table = (0, 2, 4, 6, 0)
    elif spin == 1:
        table = (0, 0, 1, 2, 0)
    base = (5 if pc else table[clears]) + int(bank >= 0)
    scaled = base
    if combo > 0:
        scaled = base * (4 + combo) // 4 if base else int(log1p(1.25 * combo))
    attack = scaled if difficult else scaled + payable(bank)
    return ((bank + 1 if difficult else -1), combo + 1, attack), base, difficult


def assert_live(board):
    assert not (board[17] & 56 or board[18] & 120), "Spawn envelope hit"
    top = next((row for row, mask in enumerate(board) if mask), HEIGHT)
    assert HEIGHT - top < 35, "Height cap hit"
    holes_bound = 0
    for col in range(10):
        seen = False
        for row in board:
            occupied = bool(row & (1 << col))
            holes_bound += seen and not occupied
            seen |= occupied
    assert holes_bound <= 50, "Column holes do not bound survival"
    return HEIGHT - top, holes_bound


def audit(game):
    raw = game["raw"]
    assert raw == seed_draws(game["seed"], len(raw)), (
        "Raw stream disagrees with reset seed"
    )
    draws = tuple(map(PIECES.index, raw))
    rules = shapes_and_kicks()
    draw = hold = lock = rows = 0
    bank = combo = -1
    board = [0] * HEIGHT
    totals = Counter()
    run_lengths = Counter()
    run = height = holes = max_keys = 0
    paid = []
    returns = []
    for segment in game["segments"]:
        before = dict(draw=draw, hold=hold, bank=bank, combo=combo)
        assert before == segment["incoming"] and not any(board), "Incorrect chain entry"
        earned = 0
        start = lock
        for event in segment["steps"]:
            lock += 1
            before_bank = bank
            keys = event["keys"]
            assert len(keys) == 15 and keys.count(10) == 1, (
                f"Invalid lock marker at lock {lock}"
            )
            end = keys.index(10)
            assert keys[end + 1 :] == [11] * (14 - end)
            keys = keys[: end + 1]
            used_hold = keys[0] == 1
            assert keys.count(1) == used_hold == bool(event["move"][0])
            assert all(2 <= key <= 10 for key in keys[used_hold:])
            max_keys = max(max_keys, len(keys))
            visible = draws[draw : draw + 6]
            assert len(visible) == 6
            active = visible[0]
            kind = active
            if used_hold:
                assert hold != active, "Redundant same-type hold in archive"
                kind = hold or visible[1]
                draw += int(not hold)
                totals["empty_hold_uses"] += not hold
                totals["occupied_hold_uses"] += bool(hold)
                hold = active
            draw += 1
            actual, footprint = landing(board, kind, keys[used_hold:], rules)
            assert [int(used_hold), *actual] == event["move"], (
                f"Descriptor mismatch at lock {lock}: {actual}"
            )
            occupied = sum(row.bit_count() for row in board)
            for y, x in footprint:
                assert not blocked(board, y, x), f"Overlapping lock {lock}"
                board[y] |= 1 << x
            remaining = [row for row in board if row != FULL]
            clears = HEIGHT - len(remaining)
            board = [0] * clears + remaining
            cells = sum(row.bit_count() for row in board)
            assert occupied + 4 - 10 * clears == cells
            assert board == event["after"], f"Board mismatch at lock {lock}"
            found_height, found_holes = assert_live(board)
            height = max(height, found_height)
            holes = max(holes, found_holes)
            pc = bool(clears and not cells)
            (bank, combo, attack), base, difficult = score(
                clears, actual[-1], pc, bank, combo
            )
            assert [bank, combo, clears, attack, 0] == event["effect"], (
                f"Ledger mismatch at lock {lock}"
            )
            rows += clears
            earned += attack
            broke = before_bank >= 0 > bank
            totals["bank_breaks"] += broke
            totals["ordinary_clears"] += bool(clears and not difficult)
            totals["ordinary_attack"] += attack if not difficult else 0
            totals["difficult_clears"] += difficult
            totals["productive_attack"] += attack if difficult else 0
            totals["perfect_clears"] += pc
            if difficult:
                run += 1
                if attack > base:
                    paid.append(
                        dict(
                            lock=lock,
                            run_link=run,
                            lines=clears,
                            pc=pc,
                            base=base,
                            attack=attack,
                            uplift=attack - base,
                        )
                    )
            elif run:
                run_lengths[run] += 1
                run = 0
        assert (
            not any(board)
            and lock == segment["lock"]
            and lock - start == segment["locks"]
        )
        assert dict(draw=draw, hold=hold, bank=bank, combo=combo) == segment["outgoing"]
        delta = payable(bank) - payable(before["bank"])
        assert (earned, delta, earned + delta) == (
            segment["realized_attack"],
            segment["payable_bank_growth"],
            segment["credit"],
        )
        returns.append(
            dict(
                lock=lock,
                bank=bank,
                attack=earned,
                credit=earned + delta,
                consumed_beyond_entry_preview=max(0, draw - before["draw"] - 6),
            )
        )
    if run:
        run_lengths[run] += 1
    totals["combo_uplift"] = sum(move["uplift"] for move in paid)
    for name, value in game["scoring"].items():
        assert totals[name] == value, f"Summary mismatch for {name}"
    attack = totals["ordinary_attack"] + totals["productive_attack"]
    credit = attack + payable(bank)
    assert (lock, attack, bank, payable(bank), credit, credit / lock) == (
        game["completed_locks"],
        game["gross_attack"],
        game["terminal_bank"],
        game["terminal_payable"],
        game["total_credit"],
        game["total_app"],
    )
    assert len(draws[draw : draw + 6]) == 6
    productive_app = totals["productive_attack"] / lock
    assert productive_app == game["productive_app"]
    return dict(
        seed=game["seed"],
        initial=dict(board_cells=0, hold=None, bank=-1, combo=-1, draw=0),
        locks=lock,
        lines=rows,
        attack=attack,
        productive_app=productive_app,
        terminal_payable=payable(bank),
        total_app=credit / lock,
        terminal_bank=bank,
        terminal_combo=combo,
        terminal_draw=draw,
        terminal_hold=PIECES[hold],
        terminal_visible=raw[draw : draw + 6],
        totals=dict(totals),
        difficult_run_lengths=dict(run_lengths),
        paid_locks=paid,
        maximum_keys=max_keys,
        maximum_height=height,
        maximum_column_holes_bound=holes,
        segments=returns,
        no_native_or_environment_process=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saved", type=Path)
    args = parser.parse_args()
    data = args.saved.read_bytes()
    records = [json.loads(line) for line in data.splitlines() if line]
    print(
        json.dumps(
            dict(
                sha256=sha256(data).hexdigest(),
                records=[audit(game) for game in records[1:]],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
