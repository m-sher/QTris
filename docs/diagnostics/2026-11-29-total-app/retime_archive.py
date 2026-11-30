"""Gauge blockwise return gains on an archived zero-garbage trajectory."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from archives import native_scorer, reconstruct, snapshot_rows
from offline_frontier import BITS, native_modules


ROWS, COLS = 40, 10
COL_BITS = np.uint16(1) << np.arange(COLS, dtype=np.uint16)
ROW_MASK = (1 << COLS) - 1
TARGET = 1.2


def potential(bank):
    return np.where(bank >= 4, bank, 0)


@dataclass(frozen=True)
class Archive:
    boards: np.ndarray
    bank: np.ndarray
    combo: np.ndarray
    hold: np.ndarray
    raw: np.ndarray
    stream: np.ndarray
    moves: np.ndarray
    keys: np.ndarray
    effects: np.ndarray


def observations(stream, raw, hold):
    return np.column_stack((stream[raw], hold, stream[raw[:, None] + np.arange(1, 6)]))


def read_archive(engine, snapshot, start, length):
    rows = list(islice(snapshot_rows(snapshot), start, start + length + 1))
    if len(rows) != length + 1:
        raise ValueError("Snapshot ended before the requested endpoint")
    bcg = np.stack([row[0] for row in rows])
    if bcg[:, 2].any() or np.any(np.diff(bcg[:, 0]) < 0):
        raise ValueError("Archive segment contains pending garbage or a B2B break")
    bank, combo = bcg[:, 0], bcg[:, 1]
    boards = np.zeros((len(rows), ROWS), dtype=np.uint16)
    boards[:, -24:] = (np.stack([row[1] for row in rows]) * COL_BITS).sum(
        axis=2, dtype=np.uint16
    )
    pieces = np.stack([row[4] for row in rows])
    hold = pieces[:, 1]
    empty_hold = (hold[:-1] == 0) & (hold[1:] != 0)
    advance = 1 + empty_hold
    raw = np.r_[0, np.cumsum(advance)]
    stream = [pieces[0, 0], *pieces[0, 2:]]
    for i, amount in enumerate(advance):
        stream.extend(pieces[i + 1, -amount:])
    stream = np.asarray(stream, dtype=np.int64)
    logged = np.column_stack((pieces[:, 0], pieces[:, 2:]))
    reconstructed = stream[raw[:, None] + np.arange(logged.shape[1])]
    if not np.array_equal(logged, reconstructed):
        raise ValueError("Recorded preview overlap does not match reconstructed draws")

    moves = np.empty((length, 5), dtype=np.int8)
    keys = np.empty((length, 15), dtype=np.int8)
    effects = np.empty((length, 5), dtype=np.int32)
    scorer = None
    for first in range(0, length, 128):
        stop = min(first + 128, length)
        batch = engine.enumerate(
            boards[first:stop],
            observations(stream, raw[first:stop], hold[first:stop]),
            bank[first:stop],
            combo[first:stop],
        )
        for j, i in enumerate(range(first, stop)):
            slots = np.arange(batch.offsets[j], batch.offsets[j + 1])
            after = batch.effects[slots]
            matches = slots[
                (after[:, 0] == bank[i + 1])
                & (after[:, 1] == combo[i + 1])
                & (after[:, 4] == 0)
                & (batch.next_pieces[slots, 1] == hold[i + 1])
                & (~empty_hold[i] | (batch.moves[slots, 0] != 0))
                & np.all(batch.boards[slots] == boards[i + 1], axis=1)
            ]
            if not len(matches):
                raise ValueError(
                    f"No exact native archive transition at row {start + i}"
                )
            if len(np.unique(batch.effects[matches, 3])) > 1:
                scorer = scorer or native_scorer()
                event = reconstruct(scorer, start + i, rows[i], rows[i + 1], Counter())
                if event is None:
                    raise ValueError(f"Ambiguous archived score at row {start + i}")
                matches = matches[batch.effects[matches, 3] == event.attack]
                if not len(matches):
                    raise ValueError(
                        f"Archived attack has no executable alias at {start + i}"
                    )
            action = matches[0]
            moves[i], keys[i], effects[i] = (
                batch.moves[action],
                batch.keys[action],
                batch.effects[action],
            )
    if start == 29992 and length == 9999:
        if (
            boards[0].any()
            or bank[0] != -1
            or bank[-1] != 3656
            or effects[:, 3].sum() != 5670
        ):
            raise ValueError(
                "Full native baseline differs from the audited 9,999-lock segment"
            )
    return Archive(boards, bank, combo, hold, raw, stream, moves, keys, effects)


def alignment_table(goal, max_deletions):
    """Map each row mask to the counts of deletions below it that admit it."""
    allowed = np.zeros((ROWS, ROW_MASK + 1), dtype=np.uint64)
    patterns = np.arange(ROW_MASK + 1, dtype=np.uint16)
    for deleted in range(max_deletions + 1):
        shifted = np.zeros(ROWS, dtype=np.uint16)
        if deleted < ROWS:
            shifted[: ROWS - deleted] = goal[deleted:]
        subset = (patterns[None, :] & (ROW_MASK ^ shifted[:, None])) == 0
        allowed |= subset.astype(np.uint64) << np.uint64(deleted)
    return allowed


def compatible_rows(boards, capacity, allowed):
    """Test whether each board's old cells can be deleted or retained in goal rows."""
    bits = np.ones(len(boards), dtype=np.uint64)
    cap_masks = (
        np.uint64(1) << (capacity.astype(np.uint64) + np.uint64(1))
    ) - np.uint64(1)
    for row in range(ROWS - 1, -1, -1):
        retained = bits & allowed[row, boards[:, row]]
        bits = (retained | (bits << np.uint64(1))) & cap_masks
    return bits != 0


@dataclass(frozen=True)
class Frontier:
    boards: np.ndarray
    bank: np.ndarray
    combo: np.ndarray
    hold: np.ndarray
    raw: np.ndarray
    attack: np.ndarray


@dataclass(frozen=True)
class Edges:
    parents: np.ndarray
    moves: np.ndarray
    keys: np.ndarray
    effects: np.ndarray


def root_frontier(archive, start, initial_bank):
    return Frontier(
        archive.boards[start : start + 1],
        np.array([initial_bank]),
        archive.combo[start : start + 1],
        archive.hold[start : start + 1],
        archive.raw[start : start + 1],
        np.zeros(1, dtype=np.int64),
    )


def take_frontier(
    archive,
    end,
    width,
    reference_weight,
    first,
    pinned,
    viable,
    board,
    bank,
    combo,
    hold,
    raw,
    attack,
    capacity,
):
    if first == end:
        return [pinned, *viable[viable != pinned]]

    distance = BITS[board[viable] ^ archive.boards[first]].sum(axis=1)
    earned = attack[viable] + potential(bank[viable])
    score = earned - reference_weight * distance
    ranked = viable[np.lexsort((viable, -bank[viable], -score))]

    def identity(i):
        return board[i].tobytes(), bank[i], combo[i], hold[i], raw[i]

    reference = identity(pinned)
    seen, buckets = set(), set()
    distinct, leaders, reserve = [], [], []
    for i in ranked:
        key = identity(i)
        if key in seen or (key == reference and attack[i] <= attack[pinned]):
            continue
        seen.add(key)
        distinct.append(i)
        group = capacity[i], combo[i], hold[i], raw[i]
        if group in buckets:
            reserve.append(i)
        else:
            leaders.append(i)
            buckets.add(group)
    preferred = distinct[: (width - 1) // 2]
    return list(dict.fromkeys([pinned, *preferred, *leaders, *reserve]))[:width]


def advance(
    engine, archive, frontier, current, end, allowed, volume_goal, width, weight
):
    batch = engine.enumerate(
        frontier.boards,
        observations(archive.stream, frontier.raw, frontier.hold),
        frontier.bank,
        frontier.combo,
    )
    parents = np.repeat(np.arange(len(frontier.bank)), np.diff(batch.offsets))
    bank, combo, _, sent, died = batch.effects.T
    hold = batch.next_pieces[:, 1]
    raw = (
        frontier.raw[parents]
        + 1
        + ((frontier.hold[parents] == 0) & (batch.moves[:, 0] != 0))
    )
    attack = frontier.attack[parents] + sent

    next_lock = current + 1
    reference = np.flatnonzero(
        (parents == 0) & np.all(batch.moves == archive.moves[current], axis=1)
    )
    if len(reference) != 1:
        raise ValueError(f"Pinned archive action became unresolved at offset {current}")
    pinned = reference[0]
    if (
        died[pinned]
        or bank[pinned] < frontier.bank[0]
        or not np.array_equal(batch.boards[pinned], archive.boards[next_lock])
        or combo[pinned] != archive.combo[next_lock]
        or hold[pinned] != archive.hold[next_lock]
        or raw[pinned] != archive.raw[next_lock]
    ):
        raise ValueError(
            f"Pinned archive replay changed physical state at offset {current}"
        )

    remaining = end - next_lock
    living = (died == 0) & (bank >= frontier.bank[parents])
    goal_hold = archive.hold[end]
    goal_combo = archive.combo[end]
    if remaining == 0:
        viable = np.flatnonzero(
            living
            & (hold == goal_hold)
            & (raw == archive.raw[end])
            & (combo == goal_combo)
            & ((bank >= 0) == (archive.bank[end] >= 0))
            & np.all(batch.boards == archive.boards[end], axis=1)
        )
        capacity = np.zeros(len(bank), dtype=np.int32)
    else:
        needs_hold = (hold == 0) & (goal_hold != 0)
        cursor_ok = raw + remaining + needs_hold == archive.raw[end]
        viable = np.flatnonzero(living & cursor_ok & ((goal_hold != 0) | (hold == 0)))
        volume = BITS[batch.boards[viable]].sum(axis=1)
        material = volume + 4 * remaining - volume_goal
        possible = (
            (material >= 0) & (material % COLS == 0) & (material <= 40 * remaining)
        )
        rows = material // COLS
        if goal_combo == -1:
            possible &= rows <= 4 * (remaining - 1)
        else:
            possible &= rows >= min(remaining, goal_combo + 1)
            if goal_combo >= remaining:
                possible &= combo[viable] == goal_combo - remaining
        viable, rows = viable[possible], rows[possible]
        capacity = np.zeros(len(bank), dtype=np.int32)
        capacity[viable] = rows
        fits = compatible_rows(batch.boards[viable], rows, allowed)
        viable = viable[fits]
    if pinned not in viable:
        raise ValueError(
            f"Endpoint bound excluded the archive witness at offset {current}"
        )

    picked = take_frontier(
        archive,
        end,
        width,
        weight,
        next_lock,
        pinned,
        viable,
        batch.boards,
        bank,
        combo,
        hold,
        raw,
        attack,
        capacity,
    )
    final = Frontier(
        *(array[picked] for array in (batch.boards, bank, combo, hold, raw, attack))
    )
    edges = Edges(
        parents[picked], batch.moves[picked], batch.keys[picked], batch.effects[picked]
    )
    return (
        final,
        edges,
        (len(bank), int(np.count_nonzero(living)), len(viable), len(picked)),
    )


def retime_block(engine, archive, start, end, bank, width, reference_weight):
    started = perf_counter()
    path = []
    states = root_frontier(archive, start, bank)
    volume = int(BITS[archive.boards[end]].sum())
    deletions = (
        int(BITS[archive.boards[start]].sum()) + 4 * (end - start) - volume
    ) // COLS
    if deletions != int(archive.effects[start:end, 2].sum()):
        raise ValueError("Archive line clears disagree with endpoint cell balance")
    allowed = alignment_table(archive.boards[end], deletions)
    counts = np.zeros(4, dtype=np.int64)
    for lock in range(start, end):
        states, edges, stats = advance(
            engine,
            archive,
            states,
            lock,
            end,
            allowed,
            volume,
            width,
            reference_weight,
        )
        path.append(edges)
        counts += stats

    paid = states.attack + potential(states.bank)
    node = int(np.lexsort((np.arange(len(paid)), -states.bank, -paid))[0])
    attack, final_bank = int(states.attack[node]), int(states.bank[node])
    ref_attack = int(archive.effects[start:end, 3].sum())
    ref_charge = int(potential(archive.bank[end]) - potential(archive.bank[start]))
    credit = int(paid[node] - potential(bank))
    pin_credit = int(paid[0] - potential(bank))
    if credit < pin_credit:
        raise ValueError("Retiming regressed below the pinned path")
    return dict(
        start=start,
        end=end,
        start_bank=bank,
        end_bank=final_bank,
        attack=attack,
        credit=credit,
        pinned_credit=pin_credit,
        archive_attack=ref_attack,
        archive_credit=ref_attack + ref_charge,
        archive_start_bank=int(archive.bank[start]),
        archive_end_bank=int(archive.bank[end]),
        gain=credit - ref_attack - ref_charge,
        gain_against_pin=credit - pin_credit,
        counts=dict(
            zip(
                ("enumerated", "living_keeps", "bound_passed", "retained"),
                map(int, counts),
                strict=True,
            )
        ),
        seconds=perf_counter() - started,
    ), unwind(path, node)


def unwind(path, node):
    moves, keys, effects = [], [], []
    for edges in reversed(path):
        moves.append(edges.moves[node].tolist())
        keys.append(edges.keys[node].tolist())
        effects.append(edges.effects[node].tolist())
        node = int(edges.parents[node])
    return dict(moves=moves[::-1], keys=keys[::-1], effects=effects[::-1])


def summarize(blocks, initial_bank):
    locks = blocks[-1]["end"] - blocks[0]["start"]
    attack = sum(block["attack"] for block in blocks)
    credit = sum(block["credit"] for block in blocks)
    arc_credit = sum(block["archive_credit"] for block in blocks)
    end_bank = blocks[-1]["end_bank"]
    if credit != attack + potential(end_bank) - potential(initial_bank):
        raise ValueError("Stitched bank accounting did not telescope")
    gap = TARGET * locks - arc_credit
    return dict(
        locks=locks,
        retimed_attack=attack,
        retimed_payable_end=int(potential(end_bank)),
        retimed_credit=credit,
        archive_credit=arc_credit,
        credit_gain=credit - arc_credit,
        retimed_app=credit / locks,
        archive_app=arc_credit / locks,
        original_gap=gap,
        fraction_of_original_gap_closed=(credit - arc_credit) / gap
        if gap > 0
        else None,
        blocks_with_positive_pin_gain=sum(
            row["gain_against_pin"] > 0 for row in blocks
        ),
        search_seconds=sum(row["seconds"] for row in blocks),
    )


def block_boundaries(length, chunk):
    boundaries = [*range(0, length, chunk), length]
    if len(boundaries) >= 3 and length - boundaries[-2] < 10:
        combined = length - boundaries[-3]
        if combined <= 20:
            del boundaries[-2]
        else:
            boundaries[-2] = length - 10
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=29992)
    parser.add_argument("--length", type=int, default=9999)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--reference-weight", type=float, default=0.10)
    parser.add_argument("--max-blocks", type=int)
    parser.add_argument("--all-paths", action="store_true")
    args = parser.parse_args()
    if (
        not 10 <= args.chunk <= 20
        or min(args.start, args.length, args.width) < 0
        or args.width == 0
        or args.length == 0
    ):
        parser.error(
            "Expected 10–20 locks per chunk, positive length and positive width"
        )
    if args.max_blocks is not None and args.max_blocks < 1:
        parser.error("Expected positive --max-blocks")

    rollout, _ = native_modules()
    engine = rollout(max_holes=50)
    started = perf_counter()
    archive = read_archive(engine, args.snapshot, args.start, args.length)
    archive_seconds = perf_counter() - started
    print(
        f"Verified {args.length} native archive transitions in {archive_seconds:.2f} s",
        flush=True,
    )
    metadata = dict(
        source=str(args.snapshot),
        first_archive_row=args.start,
        archive_length=args.length,
        archive_seconds=archive_seconds,
        chunk=args.chunk,
        width=args.width,
        reference_weight=args.reference_weight,
        scope="Offline recorded draws and fixed archive endpoints. Beam result is a lower bound on blockwise attainable gain.",
        endpoint="Exact board, hold, raw draw index and combo, with matching activation status and carried bank levels.",
    )
    blocks = []
    bank = initial_bank = int(archive.bank[0])
    for index, (start, end) in enumerate(block_boundaries(args.length, args.chunk)):
        if args.max_blocks is not None and index >= args.max_blocks:
            break
        result, path = retime_block(
            engine, archive, start, end, bank, args.width, args.reference_weight
        )
        bank = result["end_bank"]
        if result["gain_against_pin"] > 0 or args.all_paths:
            result.update(
                path=path,
                root=dict(
                    board=archive.boards[start].tolist(),
                    hold=int(archive.hold[start]),
                    combo=int(archive.combo[start]),
                    bank=result["start_bank"],
                ),
                goal=dict(
                    board=archive.boards[end].tolist(),
                    hold=int(archive.hold[end]),
                    combo=int(archive.combo[end]),
                    bank=result["end_bank"],
                ),
                raw_pieces=archive.stream[
                    archive.raw[start] : archive.raw[end] + 6
                ].tolist(),
                baseline=dict(
                    moves=archive.moves[start:end].tolist(),
                    keys=archive.keys[start:end].tolist(),
                    effects=archive.effects[start:end].tolist(),
                ),
            )
        result["archive_start"] = args.start + start
        blocks.append(result)
        if result["gain_against_pin"] or index % 25 == 0:
            print(
                args.start + start,
                end - start,
                result["gain_against_pin"],
                round(result["seconds"], 3),
                flush=True,
            )
        if index % 25 == 0:
            args.output.write_text(
                json.dumps(
                    dict(
                        **metadata,
                        summary=summarize(blocks, initial_bank),
                        blocks=blocks,
                    )
                )
                + "\n"
            )
    args.output.write_text(
        json.dumps(
            dict(**metadata, summary=summarize(blocks, initial_bank), blocks=blocks)
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
