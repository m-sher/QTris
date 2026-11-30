"""Join exact forward locks to reverse perfect-clear covers on a known seven-bag."""

import argparse
from dataclasses import dataclass
from functools import cache, lru_cache
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from tsd_pc2 import FULL_ROW, PIECES, cells, tiles

HORIZONS = (5, 10, 15, 20)
POP = np.array([mask.bit_count() for mask in range(1024)], dtype=np.uint8)
ROW_BITS = np.arange(4, dtype=np.int64) * 10


def offline():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        return import_module("offline_frontier")
    finally:
        sys.path.pop(0)


@cache
def reverse_covers():
    """Index exact final-piece complements, independently of key reachability."""
    covers = {}
    for piece_id, piece in enumerate(PIECES, 1):
        for rotation in range(4):
            shape = cells(piece, rotation)
            min_y = min(y for y, _ in shape)
            min_x = min(x for _, x in shape)
            shape = [(y - min_y, x - min_x) for y, x in shape]
            for left in range(10 - max(x for _, x in shape)):
                rows = [FULL_ROW] * (1 + max(y for y, _ in shape))
                for y, x in shape:
                    rows[y] ^= 1 << (left + x)
                signature = sum(mask << (10 * i) for i, mask in enumerate(rows))
                covers[signature] = covers.get(signature, 0) | (1 << piece_id)
    keys = np.array(sorted(covers), dtype=np.int64)
    return keys, np.array([covers[key] for key in keys], dtype=np.int32)


def final_pieces(boards):
    """Return piece-ID bit masks for each contiguous reverse cover."""
    keys, values = reverse_covers()
    active = boards != 0
    count = active.sum(axis=1)
    first = active.argmax(axis=1)
    positions = first[:, None] + np.arange(4)
    rows = np.take_along_axis(boards, np.minimum(positions, 39), axis=1)
    rows = np.where(positions < 40, rows, 0)
    contiguous = ((rows != 0) == (np.arange(4) < count[:, None])).all(axis=1)
    signature = (rows.astype(np.int64) << ROW_BITS).sum(axis=1)
    index = np.minimum(np.searchsorted(keys, signature), len(keys) - 1)
    legal = contiguous & (count > 0) & (count <= 4) & (keys[index] == signature)
    return np.where(legal, values[index], 0)


@cache
def reverse_pairs(height):
    """Index complementary two-piece covers for a fixed bottom strip."""
    full = (1 << (10 * height)) - 1
    placed = [(PIECES.index(tile.piece), tile.occupancy) for tile in tiles(height)]
    covers = {}
    for (one, left), (two, right) in combinations(placed, 2):
        if left & right:
            continue
        remaining = full ^ (left | right)
        identity = 7 * min(one, two) + max(one, two)
        covers[remaining] = covers.get(remaining, 0) | (1 << identity)
    signatures = np.array(sorted(covers), dtype=np.int64)
    return signatures, np.array([covers[key] for key in signatures], dtype=np.int64)


def pair_covers(board, lines, stream, draw, hold):
    """Match static covers against the two playable pieces under hold."""
    first_active = stream[draw]
    first_hold = np.where(hold > 0, hold, stream[draw + 1])
    slot = np.zeros(len(board), dtype=np.int64)
    for placed, following_pos, next_hold in (
        (first_active, draw + 1, hold),
        (first_hold, draw + 1 + (hold == 0), first_active),
    ):
        for other in (
            stream[following_pos],
            np.where(next_hold > 0, next_hold, stream[following_pos + 1]),
        ):
            order = 7 * (np.minimum(placed, other) - 1) + np.maximum(placed, other) - 1
            slot |= 1 << order.astype(np.int64)

    found = np.zeros(len(board), dtype=bool)
    for height in range(1, 5):
        relevant = (lines == height) & ~board[:, :-height].any(axis=1)
        if not relevant.any():
            continue
        keys, pieces = reverse_pairs(height)
        if not len(keys):
            continue
        rows = board[relevant, -height:][:, ::-1].astype(np.int64)
        signature = (rows << ROW_BITS[:height]).sum(axis=1)
        index = np.minimum(np.searchsorted(keys, signature), len(keys) - 1)
        found[relevant] = (keys[index] == signature) & (
            (pieces[index] & slot[relevant]) != 0
        )
    return found


@cache
def tile_index():
    index = [[] for _ in range(20)]
    for tile in tiles(2):
        for bit in range(20):
            if tile.occupancy & (1 << bit):
                index[bit].append((PIECES.index(tile.piece), tile.occupancy))
    return index


@lru_cache(maxsize=262_144)
def fills_strip(gaps, counts):
    """Solve the static two-row exact cover by branching on one uncovered cell."""
    if not gaps:
        return not any(counts)
    cell = (gaps & -gaps).bit_length() - 1
    for piece, mask in tile_index()[cell]:
        if counts[piece] and gaps & mask == mask:
            left = counts[:piece] + (counts[piece] - 1,) + counts[piece + 1 :]
            if fills_strip(gaps ^ mask, left):
                return True
    return False


@lru_cache(maxsize=32_768)
def piece_counts(draws, hold, locks):
    if not locks:
        return frozenset({(0,) * 7})
    options = [(draws[0], draws[1:], hold)]
    if draws[0] != hold:
        options.append((hold or draws[1], draws[1 + (hold == 0) :], draws[0]))
    results = set()
    for piece, tail, new_hold in options:
        for counts in piece_counts(tail, new_hold, locks - 1):
            i = piece - 1
            results.add(counts[:i] + (counts[i] + 1,) + counts[i + 1 :])
    return frozenset(results)


def strip_covers(board, lines, stream, draw, hold, locks):
    """Match two-row exact covers using only multisets available through hold."""
    found = np.zeros(len(board), dtype=bool)
    possible = np.flatnonzero((lines == 2) & ~board[:, :-2].any(axis=1))
    for i in possible:
        current = int(board[i, -1]) | int(board[i, -2]) << 10
        draws = tuple(map(int, stream[draw[i] : draw[i] + locks + 1]))
        counts = piece_counts(draws, int(hold[i]), locks)
        found[i] = any(fills_strip(((1 << 20) - 1) ^ current, c) for c in counts)
    return found


@dataclass(frozen=True)
class Layer:
    board: np.ndarray
    draw: np.ndarray
    hold: np.ndarray
    bank: np.ndarray
    combo: np.ndarray
    attack: np.ndarray
    parents: np.ndarray | None = None
    keys: np.ndarray | None = None
    moves: np.ndarray | None = None
    effects: np.ndarray | None = None


def payable(bank):
    return np.where(bank >= 4, bank, 0)


def initials(bank, combo):
    return Layer(
        np.zeros((1, 40), np.uint16),
        np.zeros(1, np.int32),
        np.zeros(1, np.int32),
        np.array([bank], np.int32),
        np.array([combo], np.int32),
        np.zeros(1, np.int32),
    )


def available(stream, draw, hold):
    second = np.where(hold != 0, hold, stream[draw + 1])
    return (1 << stream[draw]) | (1 << second)


def distinct(order, boards, draw, hold, bank, combo):
    if not len(order):
        return order
    keys = np.column_stack(
        (
            boards[order],
            draw[order],
            hold[order],
            np.minimum(bank[order], 4) + 1,
            combo[order] + 1,
        )
    ).astype(np.uint16)
    encoded = (
        np.ascontiguousarray(keys).view(np.dtype((np.void, keys.shape[1] * 2))).ravel()
    )
    _, first = np.unique(encoded, return_index=True)
    return order[np.sort(first)]


def shortlist(board, draw, hold, bank, combo, attack, cost, stream, depth, args):
    occupied_rows = np.count_nonzero(board, axis=1)
    volume = POP[board].sum(axis=1, dtype=np.int32)
    current_credit = attack + payable(bank)
    future_credit = attack + np.maximum(bank, 0)
    near = -depth % 5
    ending = depth == args.horizon
    exits = np.flatnonzero(occupied_rows == 0)
    exit_order = exits[np.argsort(-current_credit[exits], kind="stable")]
    exits = distinct(exit_order, board, draw, hold, bank, combo)
    stats = {"distinct_empty_exits": int(len(exits))}
    if ending:
        return exits, stats

    paired = np.zeros(len(board), dtype=bool)
    if near:
        needed = (volume + 4 * near) // 10
        viable = (occupied_rows <= needed) & (volume + 4 * near <= 40 * near)
        if near == 1:
            viable &= (final_pieces(board) & available(stream, draw, hold)) != 0
        primary = np.flatnonzero(viable & (occupied_rows > 0))
        if near == 2 and len(primary):
            paired[primary] = pair_covers(
                board[primary], needed[primary], stream, draw[primary], hold[primary]
            )
        elif len(primary) and near > 2:
            paired[primary] = strip_covers(
                board[primary],
                needed[primary],
                stream,
                draw[primary],
                hold[primary],
                near,
            )
    else:
        primary = np.zeros(0, dtype=np.intp)
    stats["near_cover_actions"] = len(primary)
    stats["static_cover_matches"] = int(paired.sum())

    # Prefer complete rows in the near lane and preserve credit-rich open routes.
    primary_score = future_credit - 0.08 * cost - 0.5 * occupied_rows
    open_score = (
        future_credit + 0.08 * volume - 0.07 * cost + 0.3 * np.maximum(combo, 0)
    )
    near_order = primary[
        np.lexsort((primary, -primary_score[primary], ~paired[primary]))
    ]
    open_order = np.lexsort((np.arange(len(board)), -open_score, occupied_rows == 0))
    near_order = distinct(near_order, board, draw, hold, bank, combo)
    open_order = distinct(open_order, board, draw, hold, bank, combo)

    # Pin all completed exits in addition to the bounded open frontier.
    picked = list(exits)
    near_budget = 3 * args.width // 4
    quota = max(1, near_budget // 10)
    by_pocket = {}
    postponed = []
    for index in near_order:
        pocket = int(hold[index]), int(draw[index]), int(combo[index]) >= 0
        used = by_pocket.get(pocket, 0)
        if used < quota and len(picked) < len(exits) + near_budget:
            picked.append(index)
            by_pocket[pocket] = used + 1
        else:
            postponed.append(index)
    picked.extend(postponed[: max(0, len(exits) + near_budget - len(picked))])
    priority = np.asarray([*picked, *open_order], dtype=np.intp)
    chosen = distinct(priority, board, draw, hold, bank, combo)
    return chosen[: len(exits) + args.width], stats


def expand(engine, layer, stream, depth, room, args):
    origins = np.arange(len(layer.board))
    if depth == args.horizon:
        allowed_piece = available(stream, layer.draw, layer.hold)
        origins = origins[(final_pieces(layer.board) & allowed_piece) != 0]
    cursor = layer.draw[origins]
    preview = stream[cursor[:, None] + np.arange(1, 6)]
    pieces = np.column_stack((stream[cursor], layer.hold[origins], preview))
    batch = engine.enumerate(
        layer.board[origins], pieces, layer.bank[origins], layer.combo[origins]
    )
    generated = len(batch.moves)
    count = min(room, generated)
    parent = np.repeat(origins, np.diff(batch.offsets))[:count]
    bank, combo, _, attack, died = batch.effects[:count].T
    legal = np.flatnonzero((died == 0) & (bank >= layer.bank[parent]))
    old = parent[legal]
    boards = batch.boards[legal]
    draw = layer.draw[old] + 1 + ((batch.moves[legal, 0] != 0) & (layer.hold[old] == 0))
    hold = batch.next_pieces[legal, 1]
    bank, combo = bank[legal], combo[legal]
    gross = layer.attack[old] + attack[legal]
    if not np.array_equal(stream[draw], batch.next_pieces[legal, 0]):
        raise RuntimeError("Native lock advanced the known seven-bag incorrectly")
    if len(legal):
        selected, stats = shortlist(
            boards,
            draw,
            hold,
            bank,
            combo,
            gross,
            batch.board_cost[legal],
            stream,
            depth,
            args,
        )
    else:
        selected, stats = np.zeros(0, dtype=np.intp), {"distinct_empty_exits": 0}
    edges = legal[selected]
    next_layer = Layer(
        boards[selected],
        draw[selected],
        hold[selected],
        bank[selected],
        combo[selected],
        gross[selected],
        old[selected],
        batch.keys[edges],
        batch.moves[edges],
        batch.effects[edges],
    )
    return next_layer, dict(
        lock=depth,
        native_generated=generated,
        nodes=count,
        safe_keeps=len(legal),
        retained=len(selected),
        **stats,
    )


def witness(layers, depth, node, stream, opening_bank):
    events = []
    for at in range(depth, 0, -1):
        state = layers[at]
        start = layers[at - 1]
        parent = state.parents[node]
        events.append(
            dict(
                keys=state.keys[node].tolist(),
                move=state.moves[node].tolist(),
                effects=state.effects[node].tolist(),
                board=state.board[node].tolist(),
                raw_index=int(start.draw[parent]),
                active=int(stream[start.draw[parent]]),
                hold=int(start.hold[parent]),
            )
        )
        node = parent
    events.reverse()
    attack = sum(e["effects"][3] for e in events)
    ending_bank, combo = events[-1]["effects"][:2]
    credit = attack + int(payable(ending_bank)) - int(payable(opening_bank))
    raw_index = (
        events[-1]["raw_index"]
        + 1
        + int(events[-1]["move"][0] and events[-1]["hold"] == 0)
    )
    hold = events[-1]["active"] if events[-1]["move"][0] else events[-1]["hold"]
    return dict(
        locks=depth,
        attack=attack,
        exit=dict(raw=raw_index, hold=hold, combo=combo, bank=ending_bank),
        credited_attack=credit,
        total_app=credit / depth,
        perfect_clear_locks=[
            i for i, event in enumerate(events, 1) if not any(event["board"])
        ],
        events=events,
    )


def search(seed, engine, rng, args):
    helpers = offline()
    stream = helpers.piece_stream(rng, seed, args.horizon + 8)
    layers = [initials(args.initial_bank, args.initial_combo)]
    summaries, counts = {}, []
    nodes = native_nodes = 0
    start = perf_counter()
    status = "horizon_reached"
    for depth in range(1, args.horizon + 1):
        if perf_counter() - start >= args.seconds:
            status = "time_limit"
            break
        layer, stats = expand(
            engine, layers[-1], stream, depth, args.nodes - nodes, args
        )
        counts.append(stats)
        layers.append(layer)
        nodes += stats["nodes"]
        native_nodes += stats["native_generated"]
        if depth in HORIZONS:
            exits = np.flatnonzero(~layer.board.any(axis=1))
            routes = [
                witness(layers, depth, int(i), stream, args.initial_bank) for i in exits
            ]
            best = routes[0] if routes else None
            summaries[depth] = dict(
                routes=routes, best_credit=best["credited_attack"] if best else None
            )
        if nodes == args.nodes:
            status = "node_limit"
            break
        if not len(layer.board) and depth != args.horizon:
            status = "no_living_preserve_in_frontier"
            break
    return dict(
        seed=seed,
        initial_bank=args.initial_bank,
        initial_combo=args.initial_combo,
        status=status,
        scored_nodes=nodes,
        native_generated=native_nodes,
        seconds=perf_counter() - start,
        counts=counts,
        horizons=summaries,
    )


def verify(seed, row):
    from productive_pc10 import Step, replay, supply

    _, rng = offline().native_modules()
    stream = offline().piece_stream(rng, seed, max(HORIZONS) + 8)
    if not np.array_equal(stream[:21], supply(seed)):
        raise RuntimeError("Replay oracle disagrees with the procedural stream")
    for horizon in row["horizons"].values():
        if not horizon["routes"]:
            continue
        route = horizon["routes"][0]
        steps = tuple(
            Step(tuple(e["move"]), tuple(e["keys"]), tuple(e["effects"]))
            for e in route["events"]
        )
        result = replay(seed, stream, row["initial_bank"], row["initial_combo"], steps)
        boards = [record["board"] for record in result["records"][1:]] + [[0] * 40]
        if result["credit"] != route["credited_attack"] or boards != [
            e["board"] for e in route["events"]
        ]:
            raise RuntimeError("Replay disagrees with the saved perfect-clear witness")
        horizon["best_verified"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=52600)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=20)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--nodes", type=int, default=400_000)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--initial-bank", type=int, default=-1)
    parser.add_argument("--initial-combo", type=int, default=-1)
    parser.add_argument(
        "--verify-best",
        action="store_true",
        help="Replay the best witness at each reached horizon",
    )
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 1 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
    ):
        parser.error("Select a fresh output path and a positive seed range")
    if not (
        1 <= args.games <= 128
        and 1 <= args.width <= 4096
        and args.nodes > 0
        and np.isfinite(args.seconds)
        and args.seconds > 0
    ):
        parser.error("Select positive bounded search parameters")
    if not (-1 <= args.initial_bank <= 1000000 and -1 <= args.initial_combo <= 1000000):
        parser.error("Initial counters are outside the diagnostic range")
    native, rng = offline().native_modules()
    engine = native()
    rows = []
    for seed in range(args.seed, args.seed + args.games):
        row = search(seed, engine, rng, args)
        if args.verify_best and any(a["routes"] for a in row["horizons"].values()):
            verify(seed, row)
        rows.append(row)
        print(
            seed,
            row["status"],
            {h: a["best_credit"] for h, a in row["horizons"].items()},
            flush=True,
        )
    report = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        method=(
            "Offline known-stream search. Reverse complements filter the last lock by geometry. "
            "The native lock engine verifies reachability. Open prefixes are beam limited. "
            "The node budget caps ranked candidates and a native layer may have generated more. "
            "Time is checked between native layers."
        ),
        episodes=rows,
    )
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
