"""Find and score executable native locks within the selected source tilings."""

import argparse
from functools import cache
import json
from pathlib import Path

import numpy as np

from chain_frontier import offline

PIECES = "?IJLOSTZ"
FULL_BAG = tuple(range(1, 8))
FULL_ROW = (1 << 10) - 1


def packed(rows):
    return (0,) * (40 - len(rows)) + tuple(reversed(rows))


def tile_mask(cells):
    rows = [0] * 40
    for x, y in cells:
        rows[39 - y] |= 1 << x
    return tuple(rows)


def build_stage(engine, stage, board, bank, combo):
    tiles = tuple(
        (PIECES.index(tile["piece"]), tile_mask(tile["cells"]))
        for tile in stage["tiles"]
    )
    target = packed(stage["targets"][0]["rows"])
    required = stage["required_clears"]
    ordered_pieces = {
        hint["lock"]: (
            PIECES.index(hint["piece"])
            if isinstance(hint["piece"], str)
            else hint["piece"]
        )
        for hint in stage.get("moves", [])
        if "piece" in hint
    }

    @cache
    def visit(board, bank, combo, remaining):
        if not remaining:
            return () if board == target else None
        for index in remaining:
            piece, tile = tiles[index]
            lock = stage["locks"] - len(remaining) + 1
            if lock in ordered_pieces and piece != ordered_pieces[lock]:
                continue
            if any(a & b for a, b in zip(board, tile, strict=True)):
                continue
            expanded = tuple(a | b for a, b in zip(board, tile, strict=True))
            rows = tuple(row for row in expanded if row != FULL_ROW)
            clears = 40 - len(rows)
            expected = (0,) * clears + rows
            event = required[0] if required and len(remaining) == 1 else {}
            if clears != event.get("lines", 0):
                continue
            batch = engine.enumerate([board], [[piece, 0, *([1] * 5)]], [bank], [combo])
            matches = (
                (batch.moves[:, 0] == 0)
                & (batch.effects[:, 0] >= bank)
                & (batch.effects[:, -1] == 0)
                & np.all(batch.boards == expected, axis=1)
            )
            if "spin" in event:
                matches &= batch.moves[:, 4] == 2
            found = np.flatnonzero(matches)
            if not len(found):
                continue
            j = found[0]
            next_bank, next_combo = map(int, batch.effects[j, :2])
            suffix = visit(
                expected,
                next_bank,
                next_combo,
                tuple(i for i in remaining if i != index),
            )
            if suffix is not None:
                move = tuple(map(int, batch.moves[j, 1:]))
                return ((piece, expected, move, next_bank, next_combo), *suffix)
        return None

    path = visit(board, bank, combo, tuple(range(len(tiles))))
    if path is None:
        raise ValueError(f"No native ordering for the {stage['locks']}-lock tiling")
    visit.cache_clear()
    return path


def legal_draws(played, initial_hold):
    @cache
    def schedule(i, hold, remainder):
        if i == len(played):
            return remainder
        remainder = remainder or FULL_BAG
        for active in remainder:
            if active != played[i] and hold != played[i]:
                continue
            after_hold = hold if active == played[i] else active
            suffix = schedule(
                i + 1, after_hold, tuple(p for p in remainder if p != active)
            )
            if suffix is not None:
                return (active, *suffix)
        return None

    raw = schedule(0, initial_hold, FULL_BAG)
    if raw is None:
        raise ValueError(
            "Selected native tile order cannot follow legal seven-bag draws"
        )
    return (*raw, *FULL_BAG, *FULL_BAG)


def verify(template):
    rollout, _ = offline().native_modules()
    engine = rollout()
    start = template["start"]
    board, bank, combo = packed(start["rows"]), start["bank"], start["combo"]
    plan = []
    for stage in template["stages"]:
        reached = build_stage(engine, stage, board, bank, combo)
        plan.extend(reached)
        _, board, _, bank, combo = reached[-1]

    raw = legal_draws(tuple(event[0] for event in plan), start["hold"])
    board, bank, combo, hold = (
        packed(start["rows"]),
        start["bank"],
        start["combo"],
        start["hold"],
    )
    locks = []
    for i, (piece, expected, move, expected_bank, expected_combo) in enumerate(plan):
        active = raw[i]
        used_hold = int(piece != active)
        public = [active, hold, *raw[i + 1 : i + 6]]
        batch = engine.enumerate([board], [public], [bank], [combo])
        matches = np.flatnonzero(np.all(batch.moves == (used_hold, *move), axis=1))
        if len(matches) != 1:
            raise ValueError(f"Native placement missing at lock {i + 1}")
        j = matches[0]
        previous_bank = bank
        bank, combo, clears, attack, died = map(int, batch.effects[j])
        board = tuple(map(int, batch.boards[j]))
        hold = int(batch.next_pieces[j, 1])
        if (
            bank < previous_bank
            or died
            or board != expected
            or (bank, combo) != (expected_bank, expected_combo)
        ):
            raise ValueError(f"Native lock {i + 1} disagrees with the source board")
        locks.append(
            {
                "piece": PIECES[piece],
                "move": batch.moves[j].tolist(),
                "keys": [int(key) for key in batch.keys[j] if key != 11],
                "clears": clears,
                "attack": attack,
                "bank": bank,
                "combo": combo,
                "board_rows": list(reversed(board))[:10],
            }
        )

    if any(board):
        raise ValueError("Expected empty final board")
    final_payable = bank if bank >= 4 else 0
    initial_payable = start["bank"] if start["bank"] >= 4 else 0
    attack = sum(lock["attack"] for lock in locks)
    credit = attack + final_payable - initial_payable
    return {
        "scripted_legal_seven_bag_draws": "".join(PIECES[p] for p in raw),
        "initial_hold": PIECES[start["hold"]],
        "final_hold": PIECES[hold],
        "next_active": PIECES[raw[len(plan)]],
        "initial_bank": start["bank"],
        "final_bank": bank,
        "realized_attack": attack,
        "attack_plus_net_payable_bank": credit,
        "credited_app": credit / len(locks),
        "locks": locks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("templates", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {
        template.stem: verify(json.loads(template.read_text()))
        for template in args.templates
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
