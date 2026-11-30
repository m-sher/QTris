"""Retime a verified compound tiling across permanent row identities."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_frontier import offline
from template_route import packed, piece, replay
from tsd_pc2 import PIECES, cells

FULL = 1023


def footprint(kind, move):
    _, rotation, column, landing, _ = move
    shape = cells(PIECES[kind - 1], rotation)
    left = column - min(x for _, x in shape)
    return tuple((left + x, 39 - landing - y) for y, x in shape)


@dataclass(frozen=True)
class Tile:
    kind: int
    cells: tuple
    occupied: int


class Layout:
    def __init__(self, baseline):
        live = list(range(40))
        next_id = 40
        permanent = 0
        self.tiles = []
        self.by_kind = defaultdict(list)
        if not baseline["locks"]:
            raise ValueError("The baseline requires at least one lock")
        for event in baseline["locks"]:
            kind = piece(event["piece"])
            physical = footprint(kind, event["move"])
            if any(not (0 <= x < 10 and 0 <= y < 40) for x, y in physical):
                raise ValueError("Baseline tile falls outside of the physical board")
            xy = tuple((x, live[y]) for x, y in physical)
            occupied = sum(1 << (10 * row + x) for x, row in xy)
            if permanent & occupied or occupied.bit_count() != 4:
                raise ValueError("Baseline tiles overlap in permanent coordinates")
            permanent |= occupied
            self.by_kind[kind].append(len(self.tiles))
            self.tiles.append(Tile(kind, xy, occupied))
            rows = [row for row in live if (permanent >> (10 * row)) & FULL != FULL]
            removed = 40 - len(rows)
            rows.extend(range(next_id, next_id + removed))
            next_id += removed
            actual = [(permanent >> (10 * row)) & FULL for row in reversed(rows)]
            if removed != event["clears"] or not np.array_equal(
                actual, packed(event["board_rows"])
            ):
                raise ValueError(
                    "Lifted baseline geometry disagrees with the native witness"
                )
            live = rows
        if any(actual):
            raise ValueError("The baseline must end empty")
        self.height = (permanent.bit_length() + 9) // 10
        self.all_tiles = (1 << len(self.tiles)) - 1
        self.baseline = baseline
        self.boards = lru_cache(maxsize=32768)(self._board)
        self.options = lru_cache(maxsize=65536)(self._options)

    def _board(self, filled):
        rows, deleted = [], []
        sealed = 0
        for y in range(self.height):
            occupied = (filled >> (10 * y)) & FULL
            deleted.append(sealed)
            if occupied == FULL:
                sealed += 1
            else:
                rows.append(occupied)
        if len(rows) > 40:
            raise ValueError("The permanent-row model exceeds the physical board")
        return tuple([0] * (40 - len(rows)) + rows[::-1]), tuple(deleted)

    def _options(self, used, filled, kind):
        _, deleted_below = self.boards(filled)
        results = {}
        for tile_index in self.by_kind[kind]:
            if used & (1 << tile_index):
                continue
            tile = self.tiles[tile_index]
            projected = {(x, row - deleted_below[row]) for x, row in tile.cells}
            col = min(x for x, _ in projected)
            top = 39 - max(y for _, y in projected)
            for rot in range(4):
                shape = cells(PIECES[kind - 1], rot)
                left = col - min(x for _, x in shape)
                landing = top - min(y for y, _ in shape)
                if projected != {(left + x, 39 - landing - y) for y, x in shape}:
                    continue
                key = rot, col, landing
                if key in results and results[key] != tile_index:
                    raise RuntimeError(
                        "Distinct permanent tiles projected to the same cells"
                    )
                results[key] = tile_index
        return results


@dataclass(frozen=True)
class State:
    used: int = 0
    filled: int = 0
    draw: int = 0
    hold: int = 0
    bank: int = -1
    combo: int = -1
    attack: int = 0
    uplift: int = 0
    productive: int = 0
    last: dict | None = None
    before: "State | None" = None


def payable(bank):
    return bank if bank >= 4 else 0


def combo_uplift(attack, lines, spin, bank, empty):
    if not lines:
        return 0
    if empty:
        base = 5
    elif spin == 2:
        base = (0, 2, 4, 6, 0)[lines]
    elif spin == 1:
        base = (0, 0, 1, 2, 0)[lines]
    else:
        base = (0, 0, 1, 2, 4)[lines]
    return attack - base - int(bank >= 0)


def descendants(
    engine, layout, stream, states, room, *, difficult_only=False, required_tile=None
):
    pieces = [
        [int(stream[s.draw]), s.hold, *map(int, stream[s.draw + 1 : s.draw + 6])]
        for s in states
    ]
    boards = [layout.boards(s.filled)[0] for s in states]
    batch = engine.enumerate(
        boards, pieces, [s.bank for s in states], [s.combo for s in states]
    )
    generated = len(batch.moves)
    visited = min(generated, room)
    chosen = []
    for i, old in enumerate(states):
        start, stop = batch.offsets[i : i + 2]
        if start >= visited:
            break
        active, hold, preview = pieces[i][:3]
        options = [
            layout.options(old.used, old.filled, active),
            layout.options(old.used, old.filled, hold or preview),
        ]
        for slot in range(start, min(stop, visited)):
            bank, combo, lines, attack, died = map(int, batch.effects[slot])
            if (
                died
                or bank < old.bank
                or (difficult_only and lines and bank == old.bank)
            ):
                continue
            move = tuple(map(int, batch.moves[slot]))
            swapped, rotation, col, landing, spin = move
            index = options[swapped].get((rotation, col, landing))
            if index is None or (required_tile is not None and index != required_tile):
                continue
            tile = layout.tiles[index]
            used = old.used | (1 << index)
            filled = old.filled | tile.occupied
            expected, _ = layout.boards(filled)
            if not np.array_equal(expected, batch.boards[slot]):
                raise RuntimeError(
                    "Projected tile disagrees with native board transition"
                )
            next_draw = old.draw + 1 + bool(swapped and not old.hold)
            next_hold = int(batch.next_pieces[slot, 1])
            if batch.next_pieces[slot, 0] != stream[next_draw]:
                raise RuntimeError("Native hold consumed a different number of draws")
            empty = not any(expected)
            uplift = combo_uplift(attack, lines, spin, old.bank, empty)
            event = dict(
                stage="retimed",
                lock=used.bit_count(),
                baseline_lock=index + 1,
                raw_offset=old.draw,
                active=active,
                hold=old.hold,
                piece=tile.kind,
                keys=batch.keys[slot].tolist(),
                move=move,
                effects=[bank, combo, lines, attack, died],
                board=list(expected),
                previews=pieces[i][2:],
                combo_uplift=uplift,
                perfect=bool(lines and empty),
            )
            result = State(
                used,
                filled,
                next_draw,
                next_hold,
                bank,
                combo,
                old.attack + attack,
                old.uplift + uplift,
                old.productive + (attack if bank > old.bank else 0),
                event,
                old,
            )
            near = sum(row.bit_count() >= 8 for row in expected if row)
            score = (
                result.attack
                + max(bank, 0)
                + 0.4 * max(combo, 0)
                + 0.22 * near
                - 0.05 * batch.board_cost[slot]
            )
            chosen.append((score, result))
    return chosen, generated, visited


def shortlist(candidates, width, depth, pin):
    ranked = sorted(candidates, key=lambda row: (-row[0], -row[1].uplift))
    unique = {}
    for _, state in ranked:
        signature = state.used, state.draw, state.hold, min(state.bank, 4), state.combo
        unique.setdefault(signature, state)
    ordered = list(unique.values())
    if not width or len(ordered) <= width:
        return ordered, len(ordered)
    chosen = ordered[:width]
    if pin:
        prefix = (1 << depth) - 1
        pinned = next(
            (
                s
                for s in ordered
                if s.used == prefix and s.draw == depth and s.hold == 0
            ),
            None,
        )
        if pinned is not None and all(s is not pinned for s in chosen):
            chosen[-1] = pinned
    return chosen, len(ordered)


def summarize(state, opening_bank, complete):
    events = []
    end = state
    while state.before is not None:
        events.append(state.last)
        state = state.before
    events.reverse()
    runs = []
    run = []
    for event in events:
        if event["effects"][2]:
            run.append(event)
        else:
            if len(run) >= 3:
                runs.append(
                    dict(
                        locks=[e["lock"] for e in run],
                        uplift=sum(e["combo_uplift"] for e in run),
                    )
                )
            run = []
    if len(run) >= 3:
        runs.append(
            dict(
                locks=[e["lock"] for e in run],
                uplift=sum(e["combo_uplift"] for e in run),
            )
        )
    credit = end.attack + payable(end.bank) - payable(opening_bank)
    return dict(
        complete=complete,
        locks=len(events),
        initial_bank=opening_bank,
        realized_attack=end.attack,
        productive_attack=end.productive,
        ending_bank=end.bank,
        payable_ending_bank=payable(end.bank),
        net_payable_bank=payable(end.bank) - payable(opening_bank),
        credited_attack=credit,
        total_app=credit / len(events) if events else None,
        combo_uplift=end.uplift,
        consecutive_clear_runs=runs,
        hold=end.hold,
        raw_offset=end.draw,
        perfect_clear_locks=[e["lock"] for e in events if e["perfect"]],
        events=events,
    )


def search(
    engine,
    layout,
    stream,
    bank,
    args,
    *,
    pin=False,
    difficult_only=False,
    ordered=False,
):
    start = perf_counter()
    frontier = [State(bank=bank)]
    best = frontier[0]
    nodes = 0
    layers = []
    for depth in range(1, len(layout.tiles) + 1):
        candidates = []
        generated = visited = 0
        for first in range(0, len(frontier), args.batch):
            if nodes + visited >= args.nodes or perf_counter() - start >= args.seconds:
                break
            selected, native_count, considered = descendants(
                engine,
                layout,
                stream,
                frontier[first : first + args.batch],
                args.nodes - nodes - visited,
                difficult_only=difficult_only,
                required_tile=depth - 1 if ordered else None,
            )
            candidates.extend(selected)
            generated += native_count
            visited += considered
        nodes += visited
        frontier, distinct = shortlist(candidates, args.width, depth, pin)
        layers.append(
            dict(
                lock=depth,
                native_generated=generated,
                nodes=visited,
                matching=len(candidates),
                distinct=distinct,
                retained=len(frontier),
            )
        )
        if not frontier:
            break
        best = max(frontier, key=lambda s: (s.attack + payable(s.bank), s.uplift))
    complete = best.used == layout.all_tiles
    if complete and any(layout.boards(best.filled)[0]):
        raise RuntimeError("Full-layout witness did not return empty")
    if complete:
        status = "complete"
    elif nodes >= args.nodes:
        status = "node_limit"
    elif perf_counter() - start >= args.seconds:
        status = "time_limit"
    else:
        status = "no_continuation_in_frontier"
    return dict(
        status=status,
        nodes=nodes,
        seconds=perf_counter() - start,
        layers=layers,
        **summarize(best, bank, complete),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--witnesses",
        type=Path,
        default=Path(__file__).with_name("public_template_native_witnesses.json"),
    )
    parser.add_argument("--name", default="public_template_tt_stsd")
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--seed", type=int, default=53600)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--opening-bank", type=int, action="append")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--nodes", type=int, default=300000)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.scripted and args.verify:
        parser.error("Use a fresh output and verify only native-generator episodes")
    if not (
        1 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
        and 1 <= args.games <= 128
        and 0 <= args.width <= 4096
        and args.nodes > 0
        and np.isfinite(args.seconds)
        and args.seconds > 0
        and 1 <= args.batch <= 128
    ):
        parser.error("Invalid search bounds")
    opening = args.opening_bank or [-1, 4]
    if any(not -1 <= bank <= 100000 for bank in opening):
        parser.error("Invalid opening bank")
    baseline = json.loads(args.witnesses.read_text())[args.name]
    if baseline["initial_hold"] != "?":
        parser.error("Retile requires an empty board and empty initial hold")
    layout = Layout(baseline)
    native, rng = offline().native_modules()
    engine = native()
    if args.scripted:
        raw = list(map(piece, baseline["scripted_legal_seven_bag_draws"]))
        if len(raw) < len(layout.tiles) + 7 or any(
            set(raw[i : i + 7]) != set(range(1, 8)) for i in range(0, len(raw) - 6, 7)
        ):
            parser.error(
                "The scripted witness needs complete legal seven-bags and spare draws"
            )
        streams = [(None, np.asarray(raw))]
    else:
        streams = [
            (seed, offline().piece_stream(rng, seed, len(layout.tiles) + 8))
            for seed in range(args.seed, args.seed + args.games)
        ]
    episodes = []
    for seed, stream in streams:
        for bank in opening:
            row = search(engine, layout, stream, bank, args, pin=args.scripted)
            row["seed"] = seed
            if args.verify and row["locks"]:
                replay(
                    seed,
                    dict(
                        draw=0,
                        hold=0,
                        board=np.zeros(40, np.uint16),
                        bank=bank,
                        combo=-1,
                    ),
                    row,
                )
                row["verified_real_playback"] = True
            episodes.append(row)
            print(
                seed,
                bank,
                row["status"],
                row["locks"],
                row["credited_attack"],
                row["combo_uplift"],
                flush=True,
            )
    with args.output.open("x") as output:
        report = dict(
            layout=args.name,
            permanent_rows=layout.height,
            tiles=len(layout.tiles),
            method="Offline known-stream bounded witness search. Each key path passed the native placement engine.",
            config={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            episodes=episodes,
        )
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
