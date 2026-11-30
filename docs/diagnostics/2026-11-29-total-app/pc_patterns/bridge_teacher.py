"""Search known-stream perfect-clear chains with exact retrograde bridges."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_frontier import POP, offline


INTERVALS = (5, 10, 15, 20)
RECORD = np.dtype(
    [
        ("key", "<u8"),
        ("depth", "u1"),
        ("credit", "u1"),
        ("first", "u1"),
        ("count", "u1"),
    ]
)
RECIPE_SIZE = np.array([0, 1, 7, 43])


class Database:
    def __init__(self, table, recipes, height):
        if table.stat().st_size % RECORD.itemsize or not table.stat().st_size:
            raise ValueError("Expected a nonempty packed 12-byte reverse table")
        self.table = np.memmap(table, mode="r", dtype=RECORD)
        self.keys = np.ascontiguousarray(self.table["key"])
        depths = self.table["depth"]
        if (
            np.any(self.keys[1:] <= self.keys[:-1])
            or np.any(self.keys >> (height * 10))
            or np.any((depths < 1) | (depths > 3))
        ):
            raise ValueError("Reverse table rows are invalid")
        self.height = height
        self.shift = np.arange(height, dtype=np.uint64) * 10
        self.offsets = np.empty(len(depths) + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(RECIPE_SIZE[depths], out=self.offsets[1:])
        if int(self.offsets[-1]) != recipes.stat().st_size:
            raise ValueError("Reverse table and recipes disagree in length")
        self.recipes = np.memmap(recipes, mode="r", dtype=np.uint8)

    def match(self, stream, boards, cursors, holds, depth):
        eligible = ~boards[:, : -self.height].any(axis=1)
        selected = np.flatnonzero(eligible)
        result = np.full(len(boards), -1, dtype=np.int16)
        if not len(selected):
            return result
        bottom_up = boards[selected, -self.height :][:, ::-1].astype(np.uint64)
        keys = (bottom_up << self.shift).sum(axis=1)
        table_idx = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        matches = (self.keys[table_idx] == keys) & (
            self.table["depth"][table_idx] == depth
        )
        selected, table_idx = selected[matches], table_idx[matches]
        if not len(selected):
            return result
        size = RECIPE_SIZE[depth]
        geometry = self.recipes[self.offsets[table_idx, None] + np.arange(size)]
        order = np.stack(
            [stream.mask(int(cursors[i]), int(holds[i]), depth) for i in selected]
        )
        compatible = (geometry & order).any(axis=1)
        result[selected[compatible]] = self.table["credit"][table_idx[compatible]]
        return result


class Stream:
    def __init__(self, draws):
        self.draws = draws
        self.codes = lru_cache(maxsize=16384)(self._codes)
        self.mask = lru_cache(maxsize=16384)(self._mask)

    def _codes(self, cursor, hold, length):
        if not length:
            return {0}
        active = int(self.draws[cursor])
        choices = [(active, hold, cursor + 1)]
        if active != hold:
            choices.append(
                (hold or int(self.draws[cursor + 1]), active, cursor + 1 + (hold == 0))
            )
        return {
            first - 1 + 7 * suffix
            for first, after_hold, after_cursor in choices
            for suffix in self.codes(after_cursor, after_hold, length - 1)
        }

    def _mask(self, cursor, hold, length):
        out = np.zeros(RECIPE_SIZE[length], dtype=np.uint8)
        for code in self.codes(cursor, hold, length):
            out[code // 8] |= 1 << (code % 8)
        return out


@dataclass(frozen=True)
class State:
    board: np.ndarray
    cursor: int = 0
    hold: int = 0
    bank: int = -1
    combo: int = -1
    attack: int = 0
    last: dict | None = None
    previous: "State | None" = None
    segments: tuple = ()


class Budget:
    def __init__(self, nodes, seconds):
        self.limit = nodes
        self.seconds = seconds
        self.start = perf_counter()
        self.nodes = self.native_generated = 0

    def expired(self):
        return self.nodes >= self.limit or perf_counter() - self.start >= self.seconds

    def account(self, generated):
        visited = min(generated, self.limit - self.nodes)
        self.nodes += visited
        self.native_generated += generated
        return visited


@dataclass
class Edges:
    paths: list
    native: object
    slots: np.ndarray
    parents: np.ndarray
    boards: np.ndarray
    cursor: np.ndarray
    hold: np.ndarray
    bank: np.ndarray
    combo: np.ndarray
    attack: np.ndarray
    cost: np.ndarray
    native_active: np.ndarray

    def child(self, index, source="forward"):
        parent = self.paths[self.parents[index]]
        slot = self.slots[index]
        event = dict(
            stage="bridge teacher",
            lock=len(parent.segments),
            source=source,
            active=int(self.native_active[index]),
            hold=parent.hold,
            raw_offset=parent.cursor,
            board=self.boards[index].tolist(),
            move=self.native.moves[slot].tolist(),
            effects=self.native.effects[slot].tolist(),
            keys=self.native.keys[slot].tolist(),
        )
        return State(
            self.boards[index].copy(),
            int(self.cursor[index]),
            int(self.hold[index]),
            int(self.bank[index]),
            int(self.combo[index]),
            int(self.attack[index]),
            event,
            parent,
            parent.segments,
        )


def edges(engine, stream, states, budget):
    cursor = np.array([state.cursor for state in states])
    hold = np.array([state.hold for state in states])
    bank = np.array([state.bank for state in states])
    draws = stream.draws
    observations = np.column_stack(
        (draws[cursor], hold, draws[cursor[:, None] + np.arange(1, 6)])
    )
    batch = engine.enumerate(
        [s.board for s in states], observations, bank, [s.combo for s in states]
    )
    visited = budget.account(len(batch.moves))
    parent = np.repeat(np.arange(len(states)), np.diff(batch.offsets))[:visited]
    next_bank, next_combo, _, attack, died = batch.effects[:visited].T
    slots = np.flatnonzero((died == 0) & (next_bank >= bank[parent]))
    p = parent[slots]
    new_cursor = cursor[p] + 1 + ((hold[p] == 0) & (batch.moves[slots, 0] != 0))
    if not np.array_equal(draws[new_cursor], batch.next_pieces[slots, 0]):
        raise RuntimeError("Native hold diverged from the procedural stream")
    return Edges(
        states,
        batch,
        slots,
        p,
        batch.boards[slots],
        new_cursor,
        batch.next_pieces[slots, 1],
        next_bank[slots],
        next_combo[slots],
        np.array([s.attack for s in states])[p] + attack[slots],
        batch.board_cost[slots],
        draws[cursor[p]],
    )


def context(state):
    return state.cursor, state.hold, state.combo, min(state.bank, 4)


def credit(state):
    return state.attack + (state.bank if state.bank >= 4 else 0)


def save_exit(exits, state):
    key = context(state)
    if key not in exits or credit(state) > credit(exits[key]):
        exits[key] = state


def collect_edges(engine, stream, states, budget, chunk):
    for i in range(0, len(states), chunk):
        if budget.expired():
            return
        yield edges(engine, stream, states[i : i + chunk], budget)


def dedup(proposed, width):
    ordered = sorted(proposed, key=lambda row: -row[0])
    kept, seen = [], set()
    for _, state in ordered:
        key = state.board.tobytes(), context(state)
        if key not in seen:
            seen.add(key)
            kept.append(state)
            if len(kept) == width:
                break
    return kept


def propose(layer, chosen, scores, limit, source="forward"):
    if not len(chosen):
        return []
    order = chosen[np.argsort(-scores[chosen], kind="stable")[:limit]]
    return [(float(scores[i]), layer.child(i, source)) for i in order]


def bridge(engine, db, stream, start, depth, budget, args):
    exits = {}
    states = start
    for jumps in range(depth, 0, -1):
        proposed = []
        for layer in collect_edges(engine, stream, states, budget, args.batch):
            if jumps == 1:
                for child in np.flatnonzero(~layer.boards.any(axis=1)):
                    save_exit(exits, layer.child(child, "retrograde"))
            else:
                prior = db.match(
                    stream, layer.boards, layer.cursor, layer.hold, jumps - 1
                )
                compatible = np.flatnonzero(prior >= 0)
                rank = layer.attack + np.maximum(layer.bank, 0) + prior
                proposed.extend(
                    propose(
                        layer, compatible, rank, args.suffix_width * 2, "retrograde"
                    )
                )
        states = dedup(proposed, args.suffix_width)
        if jumps > 1 and not states:
            break
    return exits.values()


def segment(engine, db, stream, start, horizons, budget, args, counters):
    outputs = {target: {} for target in horizons}
    states = [start]
    for depth in range(1, max(horizons) + 1):
        if not states or budget.expired():
            break
        proposed, joins = [], []
        next_checkpoint = next(h for h in horizons if h >= depth)
        distance = next_checkpoint - depth
        suffix_target = depth + args.bridge_depth
        for layer in collect_edges(engine, stream, states, budget, args.batch):
            occupied = POP[layer.boards].sum(axis=1, dtype=np.int32)
            if depth in outputs:
                for index in np.flatnonzero(occupied == 0):
                    save_exit(outputs[depth], layer.child(index))
            warm = layer.attack + np.maximum(layer.bank, 0)
            ranks = (
                warm
                + 0.10 * occupied
                - 0.08 * layer.cost
                + 0.3 * np.maximum(layer.combo, 0)
            )
            if distance:
                rows = np.count_nonzero(layer.boards, axis=1)
                fits = rows <= (occupied + 4 * distance) // 10
                ranks += 0.8 * fits
            if 1 <= distance <= 3:
                prospective = db.match(
                    stream, layer.boards, layer.cursor, layer.hold, distance
                )
                ranks += np.where(prospective >= 0, 1.5 + 0.2 * prospective, 0)
            if suffix_target in outputs:
                prior = db.match(
                    stream, layer.boards, layer.cursor, layer.hold, args.bridge_depth
                )
                valid = np.flatnonzero(prior >= 0)
                counters["compatible_bridge_boards"] += len(valid)
                joins.extend(propose(layer, valid, warm + prior, args.bridges * 2))
            proposed.extend(
                propose(layer, np.arange(len(layer.slots)), ranks, args.width * 2)
            )

        if joins and not budget.expired():
            seeds = dedup(joins, args.bridges)
            counters["verified_bridge_seeds"] += len(seeds)
            for result in bridge(
                engine, db, stream, seeds, args.bridge_depth, budget, args
            ):
                counters["native_bridge_exits"] += 1
                save_exit(outputs[suffix_target], result)
        states = dedup(proposed, args.width)
    return outputs


def witness(state, locks):
    events = []
    final = state
    while state.previous is not None:
        events.append(dict(state.last, lock=locks - len(events)))
        state = state.previous
    events.reverse()
    if len(events) != locks:
        raise RuntimeError("DP path length disagrees with the ending lock")
    classify = offline().classify_productive
    combo_uplift = productive = 0
    opening_bank = -1
    perfect_clears = []
    for event in events:
        end_bank, _, cleared, attack, _ = event["effects"]
        volume = sum(int(row).bit_count() for row in event["board"])
        _, uplift, difficult = classify(
            cleared, event["move"][4], opening_bank, end_bank, attack, volume
        )
        if cleared and not volume:
            perfect_clears.append(event["lock"])
        combo_uplift += uplift
        productive += attack if difficult else 0
        opening_bank = end_bank
    return dict(
        locks=locks,
        attack=final.attack,
        bank=final.bank,
        ending_payable=credit(final) - final.attack,
        hold=final.hold,
        raw_offset=final.cursor,
        combo=final.combo,
        credited_attack=credit(final),
        total_app=credit(final) / locks,
        productive_attack=productive,
        combo_uplift=combo_uplift,
        perfect_clear_locks=perfect_clears,
        retrograde_locks=sum(event["source"] == "retrograde" for event in events),
        segments=final.segments,
        events=events,
    )


def run(engine, rng, db, seed, horizons, args):
    stream = Stream(offline().piece_stream(rng, seed, args.locks + 9))
    start = State(np.zeros(40, dtype=np.uint16))
    dp = {0: {context(start): start}}
    budget = Budget(args.nodes, args.seconds)
    counters = Counter()
    for t in range(0, args.locks, 5):
        exits = dp.get(t, {})
        requested = tuple(h for h in horizons if t + h <= args.locks)
        if not exits or not requested:
            continue
        ranked = sorted(
            exits.values(), key=lambda s: (-credit(s), s.hold, s.cursor, -s.combo)
        )
        scheduled = ranked[: args.entries] if args.entries else ranked
        counters["unexpanded_entry_cap"] += len(ranked) - len(scheduled)
        for root in scheduled:
            if budget.expired():
                break
            counters["searched_entries"] += 1
            found = segment(engine, db, stream, root, requested, budget, args, counters)
            for length, completions in found.items():
                finish = dp.setdefault(t + length, {})
                for final in completions.values():
                    save_exit(finish, replace(final, segments=(*root.segments, length)))
        if budget.expired():
            break

    reached = {t: es for t, es in sorted(dp.items()) if t and es}
    summaries = {}
    for t, es in reached.items():
        ranked = sorted(es.values(), key=credit, reverse=True)
        summaries[t] = dict(
            best=witness(ranked[0], t),
            retained_contexts=[
                dict(
                    cursor=s.cursor,
                    hold=s.hold,
                    combo=s.combo,
                    bank=s.bank,
                    credit=credit(s),
                )
                for s in ranked
            ],
        )
    time_taken = perf_counter() - budget.start
    return dict(
        seed=seed,
        segment_lengths=horizons,
        cap=args.locks,
        reached_cap=args.locks in reached,
        longest_return=max(reached, default=0),
        nodes=budget.nodes,
        native_generated=budget.native_generated,
        seconds=time_taken,
        time_cap_reached=time_taken >= args.seconds,
        node_cap_reached=budget.nodes >= args.nodes,
        searches=dict(counters),
        at_locks=summaries,
    )


def segment_lengths(value):
    try:
        out = tuple(sorted(set(map(int, value.split(",")))))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected comma-separated segment lengths"
        ) from exc
    if not out or any(n not in INTERVALS for n in out):
        raise argparse.ArgumentTypeError("Segment lengths are 5,10,15,20")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--recipes", type=Path, required=True)
    p.add_argument("--height", type=int, default=4)
    p.add_argument("--seed", type=int, default=53200)
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--locks", type=int, default=100)
    p.add_argument("--segments", type=segment_lengths, action="append")
    p.add_argument("--width", type=int, default=96)
    p.add_argument(
        "--entries",
        type=int,
        default=8,
        help="Maximum DP entries expanded per lock, 0 for all",
    )
    p.add_argument("--bridge-depth", type=int, default=3)
    p.add_argument("--bridges", type=int, default=24)
    p.add_argument("--suffix-width", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--nodes", type=int, default=500000)
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--verify-longest", action="store_true")
    args = p.parse_args()
    if args.output.exists() or not (
        1 <= args.height <= 6
        and 1 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
        and 5 <= args.locks <= 1000
        and args.locks % 5 == 0
        and 1 <= args.bridge_depth <= 3
        and min(
            args.width,
            args.bridges,
            args.suffix_width,
            args.batch,
            args.nodes,
            args.seconds,
        )
        > 0
        and args.entries >= 0
        and np.isfinite(args.seconds)
    ):
        p.error("Choose a fresh output and valid search limits")
    native, rng = offline().native_modules()
    engine = native()
    db = Database(args.table, args.recipes, args.height)
    configs = args.segments or [INTERVALS]
    episodes = []
    for lengths in configs:
        for seed in range(args.seed, args.seed + args.games):
            result = run(engine, rng, db, seed, lengths, args)
            if args.verify_longest and result["longest_return"]:
                from template_route import replay

                best = result["at_locks"][result["longest_return"]]["best"]
                replay(
                    seed,
                    dict(
                        draw=0, hold=0, board=np.zeros(40, np.uint16), bank=-1, combo=-1
                    ),
                    best,
                )
                best["verified_real_playback"] = True
            episodes.append(result)
            print(seed, lengths, result["longest_return"], result["nodes"], flush=True)
    report = dict(
        method="Privileged known-stream bounded teacher. The table filters geometric endings by actual playable recipe order, then native locks validate each accepted bridge. Empty entries carry real hold, raw cursor, bank and combo.",
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        episodes=episodes,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
