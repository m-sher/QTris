"""Export replay-verified public roots for paired first-action comparisons."""

import argparse
from collections import Counter
import ctypes
from itertools import islice
import json
from pathlib import Path

import numpy as np

from archives import metrics, native_scorer, reconstruct, snapshot_rows

BOARD_ROWS, VISIBLE_ROWS = 40, 24
BOARD_COLS, MAX_KEYS = 10, 15
PAD = 11
BITS = np.uint16(1) << np.arange(BOARD_COLS, dtype=np.uint16)
FULL_BAG = 127
KIND = {"control": 0, "pc": 1, "combo": 2}


def full_board(rows):
    board = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
    for i, row in enumerate(rows, start=BOARD_ROWS - len(rows)):
        board[i] = [cell == "#" for cell in row]
    return board


def tracked_exposures(events):
    mask = 0
    result = []
    previous = None
    for event in events:
        public = event.geometry
        preview = public["previews"][:5]
        pieces = public["active_and_hold"][0] + preview
        if previous is not None:
            previous_hold = previous["active_and_hold"][1]
            empty_hold = (
                previous_hold == "?"
                and previous["placement_piece_rotation_column_row_spin_hold"][-1]
            )
            pieces = preview[-(2 if empty_hold else 1) :]
        mask = advance_bag(mask, pieces, event.index)
        advance_bag(mask, public["previews"][5:], event.index)
        result.append(mask)
        previous = public
    return result


def advance_bag(mask, pieces, row):
    for name in pieces:
        bit = 1 << "IJLOSTZ".index(name)
        if not mask:
            mask = FULL_BAG
        if not mask & bit:
            raise ValueError(f"Recorded seven-bag exposure repeats at row {row}")
        mask ^= bit
    return mask


def native_enumerator():
    directory = Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv"
    path = next(directory.glob("pathfinder*.so"))
    function = ctypes.PyDLL(str(path)).enumerate_lock_paths_c
    function.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_bool,
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.int8, ndim=2, flags="C_CONTIGUOUS"),
    ]
    function.restype = ctypes.c_int
    return function


def describe_candidates(enumerator, board_rows, active, hold, queue0):
    capacity = BOARD_ROWS * BOARD_COLS * 4 * 4
    for is_hold, piece in [(False, active), (True, hold or queue0)]:
        if is_hold and hold == active:
            continue
        output = np.empty((capacity, 5 + MAX_KEYS), dtype=np.int8)
        n = enumerator(board_rows, piece, 17, 3, is_hold, False, capacity, output)
        if n < 0:
            raise ValueError("Native candidate capacity exceeded")
        for rotation, col, row, spin, length, *keys in output[:n].tolist():
            yield piece, (int(is_hold), rotation, col, row, spin), keys[:length]


def select_actions(event, scorer, enumerator):
    geometry = event.geometry
    board = full_board(geometry["board"])
    active, hold = map("?IJLOSTZ".index, geometry["active_and_hold"])
    preview = list(map("?IJLOSTZ".index, geometry["previews"][:5]))
    board_rows = (board * BITS).sum(axis=1, dtype=np.uint16)
    expected_after = full_board(geometry["post_board"])
    expected_hold = geometry["placement_piece_rotation_column_row_spin_hold"][-1]
    actual = None
    direct = None
    for piece, descriptor, keys in describe_candidates(
        enumerator, board_rows, active, hold, preview[0]
    ):
        is_hold, *pose = descriptor
        state, clears, attack, bank, combo = scorer.lock_score(
            board, piece, *pose, event.bank, event.combo
        )
        if (
            bool(is_hold) == expected_hold
            and clears == event.clears
            and attack == event.attack
            and bank == event.post_bank
            and combo == (event.combo + 1 if clears else -1)
            and np.array_equal(state, expected_after)
        ):
            priority = (len(keys), keys, descriptor)
            if actual is None or priority < actual[0]:
                actual = priority, descriptor, keys
        if not clears or bank <= event.bank:
            continue
        if state[:20].any():
            continue
        occupied = state != 0
        holes = int(
            np.count_nonzero(np.maximum.accumulate(occupied, axis=0) & ~occupied)
        )
        if holes > 50:
            continue
        priority = (-attack, holes, int(state.sum()), len(keys), keys, descriptor)
        if direct is None or priority < direct[0]:
            direct = priority, descriptor, keys
    if actual is None:
        raise ValueError(
            f"No current executable alias reproduces archived row {event.index}"
        )

    return {
        "boards": board_rows,
        "active": active,
        "hold": hold,
        "preview": preview,
        "b2b": event.bank,
        "combo": event.combo,
        "suggested": actual[1],
        "suggested_keys": actual[2] + [PAD] * (MAX_KEYS - len(actual[2])),
        "alternative_clear": direct[1] if direct else [-1] * 5,
        "alternative_clear_keys": (
            direct[2] + [PAD] * (MAX_KEYS - len(direct[2]))
            if direct
            else [PAD] * MAX_KEYS
        ),
    }


def motifs(events):
    start = 0
    while start < len(events):
        payoff = start
        while payoff < len(events) and not events[payoff].clears:
            payoff += 1
        end = payoff
        while end < len(events) and events[end].post_bank > events[end].bank:
            end += 1
        if payoff - start >= 2 and events[start].bank >= 0:
            burst = events[payoff:end]
            if any(event.pc for event in burst):
                yield "pc", start, payoff, end
            elif len(burst) >= 3 and any(event.uplift for event in burst):
                yield "combo", start, payoff, end
        start = max(start + 1, end)


def matched_control(events, root, reserved):
    event = events[root]
    eligible = []
    for i, other in enumerate(events[:-8]):
        if other.clears or other.bank < 0:
            continue
        if any(index in reserved for index in range(i, i + 8)):
            continue
        future = events[i : i + 8]
        if any(step.pc or step.uplift or step.broke for step in future):
            continue
        rank = (
            abs(event.cells - other.cells),
            abs(len(event.geometry["board"]) - len(other.geometry["board"])),
            abs(event.bank - other.bank),
            abs(root - i),
        )
        eligible.append((rank, i))
    return min(eligible)[1] if eligible else None


def load_segment(path, start, length):
    source = islice(snapshot_rows(path), start, start + length + 1)
    scorer = native_scorer()
    audit = Counter()
    prior = next(source)
    events = []
    for i, following in enumerate(source, start):
        event = reconstruct(scorer, i, prior, following, audit)
        if event is None or event.broke:
            raise ValueError(
                f"Preserving zero-pressure archive broke at row {i}: {audit}"
            )
        events.append(event)
        prior = following
    if len(events) != length or events[0].cells or events[0].bank != -1:
        raise ValueError("Expected an unbroken archive segment beginning at reset")
    return events


def export(args):
    events = load_segment(args.snapshot, args.start, args.length)
    remainders = tracked_exposures(events)
    available = list(motifs(events))
    by_kind = {
        name: sorted(
            (row for row in available if row[0] == name),
            key=lambda row: (
                -metrics(events[row[1] : row[3]])["credited_app_with_debt"],
                row[1],
            ),
        )[: args.per_kind]
        for name in ("pc", "combo")
    }
    selected = sorted(by_kind["pc"] + by_kind["combo"], key=lambda row: row[1])
    reserved = {index for _, start, _, end in selected for index in range(start, end)}

    scorer = native_scorer()
    enumerator = native_enumerator()
    rows, evidence = [], []
    for group, (kind, start, payoff, end) in enumerate(selected):
        metadata = {
            "group": group,
            "kind": kind,
            "archive_payoff": [event.signature for event in events[payoff:end]],
            "archive_combo_uplift": sum(event.uplift for event in events[payoff:end]),
            "archive_burst": metrics(events[start:end]),
        }
        control = matched_control(events, start, reserved)
        if control is not None:
            reserved.update(range(control, control + 8))
            metadata["ordinary_control_row"] = events[control].index
        for i in range(start, min(payoff, start + args.prefixes)):
            add_root(
                rows, events, remainders, scorer, enumerator, group, kind, i, i - start
            )
        if control is not None:
            add_root(
                rows,
                events,
                remainders,
                scorer,
                enumerator,
                group,
                "control",
                control,
                -1,
            )
        evidence.append(metadata)

    fields = {
        "boards": np.uint16,
        "active": np.int8,
        "hold": np.int8,
        "preview": np.int8,
        "b2b": np.int32,
        "combo": np.int8,
        "remainder_mask": np.uint8,
        "suggested": np.int8,
        "suggested_keys": np.int8,
        "alternative_clear": np.int8,
        "alternative_clear_keys": np.int8,
        "group": np.int16,
        "kind": np.int8,
        "archive_row": np.int32,
        "prefix_index": np.int8,
    }
    arrays = {
        name: np.asarray([row[name] for row in rows], dtype=dtype)
        for name, dtype in fields.items()
    }
    np.savez_compressed(args.output, **arrays)
    manifest = {
        "source": str(args.snapshot),
        "first_archive_row": args.start,
        "verified_no_pressure_locks": args.length,
        "whole_segment": {
            **metrics(events),
            "perfect_clears": sum(e.pc for e in events),
        },
        "source_motifs": dict(Counter(kind for kind, *_ in available)),
        "exported_rows": dict(Counter(row["kind"] for row in rows)),
        "available_preserving_immediate_clear_rows": int(
            sum(array[0] >= 0 for array in arrays["alternative_clear"])
        ),
        "kind": KIND,
        "groups": evidence,
        "selection": (
            "Retrospective ten-preview teacher. Disjoint recorded motifs chosen by observed "
            "debt-adjusted attack. Controls lack PCs and positive combo uplift in their next "
            "eight archive locks and match geometry/bank approximately. Rows within the same "
            "group share one motif. These are stress probes for paired branches, not an "
            "unbiased playing-strength estimate or verified policy labels for five previews."
        ),
        "description": (
            "boards are uint16 occupancy masks, top to bottom over 40 rows, bit 0 left. "
            "preview holds next five, active and hold separate, hold 0 means empty. "
            "remainder_mask contains the seven-bag remainder after those previews, bit "
            "piece_id-1, 0 means next reveal starts a fresh bag. Descriptors use "
            "[hold, rotation, left column, absolute landing row, spin]. The executable "
            "suggested placement is the shortest current-native alias matching the recorded "
            "afterstate, hold, clears, attack and bank. Alternative -1 means no immediate "
            "preserving clear passed the conservative survival screen. Key arrays have "
            "15 slots and pad 11. Pending is zero. No actual future pieces are included."
        ),
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


def add_root(rows, events, remainders, scorer, enumerator, group, kind, i, offset):
    row = select_actions(events[i], scorer, enumerator)
    row.update(
        remainder_mask=remainders[i],
        group=group,
        kind=KIND[kind],
        archive_row=events[i].index,
        prefix_index=offset,
    )
    rows.append(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=29992)
    parser.add_argument("--length", type=int, default=9999)
    parser.add_argument("--per-kind", type=int, default=12)
    parser.add_argument("--prefixes", type=int, default=2)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
