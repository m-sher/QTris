"""Rescore saved QTris trajectories and uncompressed oracle snapshots."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import importlib.util
import json
from pathlib import Path
import struct

import numpy as np

WINDOWS = (8, 12, 16, 24, 48, 96, 192, 384, 512, 1024)
TARGET = 1.2
PIECES = "?IJLOSTZ"


def native_scorer():
    module_path = (
        Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv/CB2BSearch.py"
    )
    spec = importlib.util.spec_from_file_location("archive_lock_scorer", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CB2BSearch()


@dataclass
class Event:
    index: int
    cells: int
    post_cells: int
    bank: int
    post_bank: int
    combo: int
    clears: int
    attack: int
    broke: bool
    died: bool = False
    pc: bool = False
    uplift: int | None = None
    signature: str | None = None
    geometry: dict | None = None


def records(path):
    with path.open("rb") as stream:
        while header := stream.read(12):
            length, _ = struct.unpack("<QI", header)
            data = stream.read(length)
            if len(data) != length or len(stream.read(4)) != 4:
                raise ValueError("Truncated TFRecord")
            yield data


def varint(data, start):
    value = shift = 0
    while True:
        byte = data[start]
        start += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, start
        shift += 7


def tensor_content(data):
    start = 0
    while start < len(data):
        tag, start = varint(data, start)
        wire = tag & 7
        if wire == 0:
            _, start = varint(data, start)
        elif wire == 2:
            length, start = varint(data, start)
            if tag >> 3 == 4:
                return data[start : start + length]
            start += length
        else:
            raise ValueError(f"Unexpected TensorProto wire type {wire}")
    raise ValueError("TensorProto missing tensor_content")


def snapshot_rows(path):
    records_iter = records(path)
    for bcg in records_iter:
        board, moves, scores, pieces = (next(records_iter) for _ in range(4))
        yield (
            np.frombuffer(tensor_content(bcg), "<f4").astype(int),
            np.frombuffer(tensor_content(board), "<f4").reshape(24, 10) != 0,
            np.frombuffer(tensor_content(moves), "<f4").reshape(128, 18),
            np.frombuffer(tensor_content(scores), "<f4"),
            np.frombuffer(tensor_content(pieces), "<i8"),
        )


def decode(candidate):
    piece = int(candidate[:7].argmax()) + 1
    rotation = int(candidate[7:11].argmax())
    col = round(float(candidate[11]) * 9)
    row = round(float(candidate[12]) * 23)
    spin = int(candidate[13:17].argmax())
    return piece, rotation, col, row, spin, bool(candidate[17])


def piece_transition(pieces, following, piece, hold):
    if not hold:
        return (
            piece == pieces[0]
            and following[1] == pieces[1]
            and np.array_equal(np.r_[following[0], following[2:-1]], pieces[2:])
        )
    expected = pieces[1] or pieces[2]
    if piece != expected or following[1] != pieces[0]:
        return False
    tail = pieces[2:] if pieces[1] else pieces[3:]
    return np.array_equal(np.r_[following[0], following[2 : len(tail) + 1]], tail)


def ascii_board(board):
    if not board.any():
        return []
    return [
        "".join("#" if cell else "." for cell in row)
        for row in board[np.argmax(board.any(axis=1)) :]
    ]


def movement_signature(clears, pc, spin):
    if not clears:
        return "build"
    if pc:
        return f"PC{clears}"
    if spin == 2:
        return f"T{clears}"
    if spin:
        return f"mini{clears}"
    return "quad" if clears == 4 else f"ordinary{clears}"


def reconstruct(scorer, index, row, next_row, audit):
    bcg, board, moves, scores, pieces = row
    next_bcg, following, _, _, next_pieces = next_row
    if bcg[2] or next_bcg[2]:
        audit["pending_boundary"] += 1
        return None

    candidates = np.flatnonzero(moves[:, 7:11].any(axis=1))
    if not len(candidates):
        audit["missing_candidates"] += 1
        return None
    scores = scores[candidates]
    if not np.isfinite(scores.max()):
        audit["nonfinite_score"] += 1
        return None

    valid = []
    best_score = scores.max()
    branches = {
        False: piece_transition(pieces, next_pieces, pieces[0], False),
        True: piece_transition(pieces, next_pieces, pieces[1] or pieces[2], True),
    }
    branch_piece = {False: pieces[0], True: pieces[1] or pieces[2]}
    for candidate_index, score in zip(candidates, scores, strict=True):
        move = decode(moves[candidate_index])
        hold = move[-1]
        if not branches[hold] or move[0] != branch_piece[hold]:
            continue
        after, clears, attack, bank, combo = scorer.lock_score(
            board, *move[:-1], *bcg[:2]
        )
        if not (
            bank == next_bcg[0]
            and combo == next_bcg[1]
            and np.array_equal(after, following)
        ):
            continue
        valid.append((attack, clears, move, score))
    if len({x[0] for x in valid}) > 1:
        audit["ambiguous_attack"] += 1
        return None
    if not valid:
        audit["unmatched_successor"] += 1
        return None

    attack, clears, move, score = max(valid, key=lambda entry: entry[-1])
    cells, post_cells = int(board.sum()), int(following.sum())
    if post_cells != cells + 4 - 10 * clears:
        raise ValueError(f"Cell balance failed at oracle row {index}")

    base_attack = attack
    if clears and bcg[1] > 0:
        _, _, base_attack, _, _ = scorer.lock_score(board, *move[:-1], bcg[0], -1)
    pc = bool(clears and post_cells == 0)
    signatures = sorted(
        {movement_signature(clears, pc, candidate[4]) for _, _, candidate, _ in valid}
    )
    audit["reconstructed"] += 1
    audit["matched_below_top_score"] += int(score < best_score)
    if len(valid) > 1:
        audit["ties_same_attack"] += 1
    return Event(
        index=index,
        cells=cells,
        post_cells=post_cells,
        bank=int(bcg[0]),
        post_bank=int(next_bcg[0]),
        combo=int(bcg[1]),
        clears=clears,
        attack=int(attack),
        broke=bool(bcg[0] >= 0 and next_bcg[0] < 0),
        pc=pc,
        uplift=int(attack - base_attack),
        signature="/".join(signatures),
        geometry={
            "board": ascii_board(board),
            "post_board": ascii_board(following),
            "active_and_hold": [PIECES[p] for p in pieces[:2]],
            "previews": "".join(PIECES[p] for p in pieces[2:]),
            "placement_piece_rotation_column_row_spin_hold": list(move),
            "matching_descriptors": [list(candidate) for _, _, candidate, _ in valid],
        },
    )


def oracle_segments(path, audit):
    scorer = native_scorer()
    rows = iter(snapshot_rows(path))
    prior = next(rows)
    segment = []
    for index, current in enumerate(rows):
        event = reconstruct(scorer, index, prior, current, audit)
        if event is None:
            if segment:
                yield str(segment[0].index), segment
            segment = []
        else:
            segment.append(event)
        prior = current
    if segment:
        yield str(segment[0].index), segment


def archived_zero_segments(path):
    opener = gzip.open if path.suffix == ".gz" else open
    streams = defaultdict(list)
    with opener(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["group"] == "zero":
                streams[row["stream"]].append(row)

    for stream, rows in sorted(streams.items()):
        cells = 0
        events = []
        for row in rows:
            bank = row["b2b"]
            post_bank = bank
            if row["clear"]:
                if row["breaking"]:
                    post_bank = -1
                elif bank >= 0 or row["productive"] > 0:
                    post_bank = bank + 1
            clears = row["clear"]
            new_cells = cells + 4 - 10 * clears
            if new_cells < 0:
                raise ValueError("Recorded clears violate cell balance")
            events.append(
                Event(
                    index=row["step"],
                    cells=cells,
                    post_cells=new_cells,
                    bank=bank,
                    post_bank=post_bank,
                    combo=row["combo"],
                    clears=clears,
                    attack=int(row["attack"]),
                    broke=row["breaking"],
                    died=row["died"],
                    pc=bool(clears and new_cells == 0),
                )
            )
            cells = 0 if row["died"] else new_cells
        for event, following in zip(events, events[1:]):
            if not event.died:
                event.post_bank = following.bank
        for event in events:
            annotate_log_event(event)
        yield str(stream), events


def annotate_log_event(event):
    if not event.clears:
        event.signature = "build"
        event.uplift = 0
        return
    if event.post_bank <= event.bank:
        event.signature = f"ordinary{event.clears}"
        return
    if event.combo <= 0:
        pre_combo = event.attack
    else:
        pre_combo = next(
            (
                amount
                for amount in range(8)
                if amount * (4 + event.combo) // 4 == event.attack
            ),
            None,
        )
    if pre_combo is None:
        event.signature = f"difficult{event.clears}"
        return
    event.uplift = event.attack - pre_combo
    base = pre_combo - (event.bank >= 0)
    spin = 2 if base == 2 * event.clears else 3
    if event.clears == 4:
        spin = 0
    event.signature = movement_signature(event.clears, event.pc, spin)


def metrics(events):
    first, last = events[0], events[-1]
    attack = sum(event.attack for event in events)
    opening_credit = first.bank if first.bank >= 4 else 0
    closing_credit = last.post_bank if last.post_bank >= 4 and not last.died else 0
    earned_bank = closing_credit - opening_credit
    debt = max(first.cells - last.post_cells, 0)
    locks = len(events)
    return {
        "first": first.index,
        "last": last.index,
        "locks": locks,
        "attack": attack,
        "initial_bank": first.bank,
        "ending_bank": last.post_bank,
        "initial_payable_bank": opening_credit,
        "ending_payable_bank": closing_credit,
        "earned_bank": earned_bank,
        "cells_before": first.cells,
        "cells_after": last.post_cells,
        "cell_debt": debt,
        "credited_app": (attack + earned_bank) / locks,
        "credited_app_with_debt": (attack + earned_bank) / (locks + debt / 4),
    }


def scoring_signature(events):
    return {
        "clear_types": dict(
            Counter(event.signature for event in events if event.clears)
        ),
        "combo_uplift": sum(event.uplift or 0 for event in events),
        "unresolved_combo_uplift": sum(event.uplift is None for event in events),
        "scoring_locks": (
            [event_details(event) for event in events if event.clears]
            if len(events) <= 48
            else None
        ),
    }


def event_details(event):
    return {
        "row": event.index,
        "clears": event.clears,
        "attack": event.attack,
        "combo_uplift": event.uplift,
        "bank": event.bank,
        "post_bank": event.post_bank,
        "perfect_clear": event.pc,
        "signature": event.signature,
        "geometry": event.geometry,
    }


def longest_qualifying(stream, events, longest):
    opening_bank = np.array([event.bank if event.bank >= 4 else 0 for event in events])
    closing_bank = np.array(
        [
            0,
            *(
                event.post_bank if event.post_bank >= 4 and not event.died else 0
                for event in events
            ),
        ]
    )
    closing_cells = np.array([0, *(event.post_cells for event in events)])
    attacks = np.cumsum([0, *(event.attack for event in events)])
    positions = np.arange(len(attacks))
    opening = 5 * (attacks[:-1] + opening_bank) - 6 * positions[:-1]
    closing = 5 * (attacks + closing_bank) - 6 * positions
    starts, ends = 0, np.flatnonzero([event.broke or event.died for event in events])
    for end in [*ends, len(events)]:
        for start in range(starts, end):
            known_best = [row["locks"] if row else 0 for row in longest.values()]
            first_end = start + min(known_best) + 1
            if first_end > end:
                continue
            suffix = slice(first_end, end + 1)
            delta = closing[suffix] - opening[start]
            debt = np.maximum(events[start].cells - closing_cells[suffix], 0)
            possible = {
                "raw": delta >= 0,
                "no_cell_debt": (delta >= 0) & (debt == 0),
                "with_debt": 2 * delta >= 3 * debt,
            }
            for name, mask in possible.items():
                matches = np.flatnonzero(mask)
                if len(matches):
                    matched = first_end + int(matches[-1])
                    prior = longest[name]
                    if prior is None or matched - start > prior["locks"]:
                        longest[name] = {
                            "stream": stream,
                            **metrics(events[start:matched]),
                        }
        starts = end + 1


def count_pc_cycles(stream, events, lengths, examples):
    start = None
    for index, event in enumerate(events):
        if event.cells == 0 and start is None:
            start = index
        if event.broke or event.died:
            start = None
        if not event.pc:
            continue
        if start is not None:
            length = index + 1 - start
            lengths[length] += 1
            if length <= 20 and len(examples) < 10:
                chunk = events[start : index + 1]
                examples.append(
                    {
                        "stream": stream,
                        **metrics(chunk),
                        "events": [event_details(step) for step in chunk],
                    }
                )
        start = index + 1


def analyze(segments):
    counts = Counter()
    windows = {
        str(length): {
            "eligible": 0,
            "threshold": 0,
            "threshold_no_cell_debt": 0,
            "threshold_with_debt": 0,
            "best": None,
            "best_no_cell_debt": None,
            "best_with_debt": None,
        }
        for length in WINDOWS
    }
    signatures = Counter()
    exemplars = []
    longest = {"raw": None, "no_cell_debt": None, "with_debt": None}
    pc_lengths = Counter()
    pc_examples = []

    for stream, events in segments:
        counts["locks"] += len(events)
        counts["streams"] += 1
        counts["longest_stream"] = max(counts["longest_stream"], len(events))
        counts["breaks"] += sum(event.broke for event in events)
        counts["deaths"] += sum(event.died for event in events)
        counts["perfect_clears"] += sum(event.pc for event in events)
        if events[0].cells == 0 and events[0].bank < 0:
            counts["empty_inactive_starters"] += 1
            counts["longest_empty_inactive_start"] = max(
                counts["longest_empty_inactive_start"], len(events)
            )

        serial = 0
        while serial < len(events):
            next_serial = serial
            while next_serial < len(events) and not events[next_serial].clears:
                next_serial += 1
            setup_locks = next_serial - serial
            end = next_serial
            while (
                end < len(events)
                and events[end].clears
                and not events[end].broke
                and events[end].post_bank > events[end].bank
            ):
                end += 1
            streak = end - next_serial
            if streak:
                counts[f"difficult_run_{streak}"] += 1
            if streak >= 3 and setup_locks >= 2:
                burst = events[serial:end]
                record = {
                    "stream": stream,
                    **metrics(burst),
                    "setup_locks": setup_locks,
                }
                record["signature"] = [
                    event.signature for event in events[next_serial:end]
                ]
                signatures[",".join(record["signature"])] += 1
                record["uplift"] = sum(event.uplift or 0 for event in burst)
                record["uplift_known"] = all(
                    event.uplift is not None for event in burst
                )
                record["segment_length"] = len(events)
                record["events"] = [event_details(event) for event in burst]
                exemplars.append(record)
            serial = max(serial + 1, end)

        for length in WINDOWS:
            stats = windows[str(length)]
            for start in range(len(events) - length + 1):
                chunk = events[start : start + length]
                if any(event.broke or event.died for event in chunk):
                    continue
                record = {"stream": stream, **metrics(chunk)}
                stats["eligible"] += 1
                stats["threshold"] += record["credited_app"] >= TARGET
                stats["threshold_with_debt"] += (
                    record["credited_app_with_debt"] >= TARGET
                )
                if not record["cell_debt"]:
                    stats["threshold_no_cell_debt"] += record["credited_app"] >= TARGET
                conditions = (
                    ("best", "credited_app", True),
                    ("best_no_cell_debt", "credited_app", not record["cell_debt"]),
                    ("best_with_debt", "credited_app_with_debt", True),
                )
                for label, key, eligible in conditions:
                    if eligible and (
                        stats[label] is None or record[key] > stats[label][key]
                    ):
                        stats[label] = {**record, **scoring_signature(chunk)}
        longest_qualifying(stream, events, longest)
        count_pc_cycles(stream, events, pc_lengths, pc_examples)

    ordered = sorted(
        exemplars,
        key=lambda record: (record["credited_app_with_debt"], record["uplift"]),
        reverse=True,
    )
    return {
        "counts": dict(counts),
        "windows": windows,
        "setup_signatures": dict(signatures),
        "best_setup_streaks": ordered[:5],
        "longest_qualifying_windows": longest,
        "empty_to_empty_pc_lengths": dict(sorted(pc_lengths.items())),
        "short_pc_cycle_examples": pc_examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--logs", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    audit = Counter()
    snapshot = analyze(oracle_segments(args.snapshot, audit))
    snapshot["transition_audit"] = dict(audit)
    summary = {"snapshot": snapshot, "logs": {}}
    for log in args.logs:
        summary["logs"][str(log)] = analyze(archived_zero_segments(log))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
