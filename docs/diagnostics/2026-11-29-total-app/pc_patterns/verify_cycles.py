"""Verify static cycle witnesses using QTris's executable lock paths and scorer."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from archives import native_scorer
from export_archive_prefixes import describe_candidates, native_enumerator

PIECES = "?IJLOSTZ"
BITS = np.uint16(1) << np.arange(10, dtype=np.uint16)


def verify(name, case, scorer, enumerate_paths):
    board = np.zeros((40, 10), dtype=bool)
    hold = PIECES.index(case["initial_hold"]) if case["initial_hold"] else 0
    bank, combo, initial = 4, -1, 4
    raw = list(map(PIECES.index, case["raw_draws"]))
    if len(raw) != len(case["moves"]):
        raise ValueError("Cycle witness requires an occupied hold or no holds")
    events = []
    for i, (active, move) in enumerate(zip(raw, case["moves"], strict=True)):
        queue0 = raw[i + 1] if i + 1 < len(raw) else 1
        row_masks = (board * BITS).sum(axis=1, dtype=np.uint16)
        descriptor = tuple(move["move"])
        matches = [
            (piece, keys)
            for piece, descriptor_native, keys in describe_candidates(
                enumerate_paths, row_masks, active, hold, queue0
            )
            if descriptor_native == descriptor
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{name} lock {i + 1} descriptor {descriptor} is unavailable"
            )
        piece, keys = matches[0]
        if piece != PIECES.index(move["piece"]):
            raise ValueError("Draw/hold mismatch")
        board, clears, attack, bank, combo = scorer.lock_score(
            board, piece, *descriptor[1:], bank, combo
        )
        if descriptor[0]:
            hold = active
        if bank < 0 or np.any(board[:20]):
            raise ValueError("Cycle fails safety or preservation")
        events.append(
            {
                "move": list(descriptor),
                "keys": keys,
                "clears": clears,
                "attack": int(attack),
                "bank": bank,
                "combo": combo,
                "cells": int(board.sum()),
                "bottom_four_masks": [
                    int(row) for row in (board[-4:] * BITS).sum(axis=1, dtype=np.uint16)
                ],
            }
        )
    clearing = [event for event in events if event["clears"]]
    if [(e["clears"], e["attack"], e["move"][4]) for e in clearing[:1]] != [(2, 5, 2)]:
        raise ValueError("Expected one full TSD with an already active B2B")
    if len(clearing) != 2 or clearing[-1]["clears"] != 2 or np.any(board):
        raise ValueError(
            "Expected exactly one TSD and one terminal two-line perfect clear"
        )
    credit = sum(event["attack"] for event in events) + bank - initial
    return {
        "attack_plus_grown_bank": credit,
        "locks": len(events),
        "credited_app": credit / len(events),
        "initial_bank": initial,
        "final_hold": PIECES[hold],
        "events": events,
    }


def main():
    path = Path(__file__).with_name("tsd_pc2.json")
    cases = json.loads(path.read_text())
    scorer, paths = native_scorer(), native_enumerator()
    print(
        json.dumps(
            {
                name: verify(name, case, scorer, paths)
                for name, case in cases.items()
                if "moves" in case
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
