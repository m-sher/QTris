"""Mine exact geometry for three difficult singles followed by two full T-spins."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

from chain_audit import PIECES, shapes_and_kicks
from empty_pc5 import possible_spin
from mcts_pc_options import public_roots
from pc10_early_pc5 import output, read
from pressure_preterminal_audit import fast_holes
from public_streak_teacher import native_step
from recurrent35 import stock
from retro_boundary_hold_value import ordinal
from retro_reentry import load_rollout
from retro_retile_closure import digest
from tsd_pc2 import tiles

HEIGHT = 12
ENDPOINT_LIMIT = 64
WIDTH = 640
MAX_NATIVE = 30_000
FULL = 1023
T = PIECES.index("T")
GOAL = ((1, 3, 1), (1, 3, 1), (1, 3, 1), (1, 2, 4), (2, 2, 8))


def compact(board):
    return sum(int(row) << (10 * y) for y, row in enumerate(reversed(board)))


def full(bits):
    return [(bits >> (10 * i)) & FULL for i in range(39, -1, -1)]


def board_height(bits):
    return (bits.bit_length() + 9) // 10


def insert(dest, added):
    result = 0
    for y in range(HEIGHT):
        if y in added:
            value = FULL
        else:
            value = dest & FULL
            dest >>= 10
        result |= value << (10 * y)
    return None if dest else result


def blocked_non_t(mask, tile, width):
    occupied = tile.occupancy
    return (
        (tile.col == 0 or bool(mask & (occupied >> 1)))
        and (tile.col + width == 10 or bool(mask & (occupied << 1)))
        and bool(mask & (occupied << 10))
    )


@cache
def tile_groups(clear_rows, spin):
    groups = defaultdict(list)
    for tile in tiles(HEIGHT):
        if (tile.piece == "T") != (spin == 2):
            continue
        masks = [(tile.occupancy >> (10 * y)) & FULL for y in range(HEIGHT)]
        touched = [i for i, m in enumerate(masks) if m]
        width = (np.bitwise_or.reduce(masks).item()).bit_length() - tile.col
        for selected in combinations(touched, clear_rows):
            groups[selected].append((tile, width))
    return groups


def candidates(after, lines, spin):
    for cuts, group in tile_groups(lines, spin).items():
        filled = insert(after, cuts)
        if filled is None:
            continue
        for tile, width in group:
            if filled & tile.occupancy != tile.occupancy:
                continue
            before = filled ^ tile.occupancy
            height = board_height(before)
            if not height or any(
                not (before >> (10 * y)) & FULL for y in range(height)
            ):
                continue
            legal_spin = (
                possible_spin(before, tile)
                if spin == 2
                else blocked_non_t(before, tile, width)
            )
            if legal_spin:
                yield before, PIECES.index(tile.piece)


def endpoints(source):
    catalog = {}
    rules = shapes_and_kicks()
    for game in source["episodes"]:
        natural = []
        for i, board, bank, _, _, _ in public_roots(game, rules):
            amount = stock(board)
            if bank < 4 or amount not in (4, 8, 12, 16):
                continue
            natural.append(
                dict(
                    bits=compact(board),
                    seed=game["seed"],
                    index=i + 1,
                    stock=amount,
                )
            )
        natural.sort(
            key=lambda r: ordinal("charged-combo-end-v1", r["seed"], r["index"])
        )
        for row in natural:
            catalog.setdefault(row["bits"], row)
            if (
                sum(r["seed"] == game["seed"] for r in catalog.values())
                >= ENDPOINT_LIMIT // 8
            ):
                break
    return list(catalog.values())


def native_layer(engine, frontier, depth, goal=GOAL, guide=None):
    lines, spin, attack = goal[depth]
    before_bank, before_combo = 4 + depth, depth - 1
    options = defaultdict(dict)
    for suffix in frontier:
        after = suffix["bits"]
        for prior, piece in candidates(after, lines, spin):
            options[prior, piece].setdefault(after, []).append(suffix)
    stats = Counter(proposed=len(options))
    if guide is not None:
        options = guide.prepare(options)
        stats["guided_proposals"] = len(options)
    order = sorted(
        options,
        key=lambda key: (
            guide.proposal_rank(key) if guide is not None else (),
            board_height(key[0]),
            ordinal("reverse-minis-v1", depth, *key),
        ),
    )
    stats["unqueried"] = max(0, len(order) - MAX_NATIVE)
    order = order[:MAX_NATIVE]
    plans = {}
    for i in range(0, len(order), 192):
        chunk = order[i : i + 192]
        batch = engine.enumerate(
            [full(bits) for bits, _ in chunk],
            [[p, p, 1, 2, 3, 4, 5] for _, p in chunk],
            [before_bank] * len(chunk),
            [before_combo] * len(chunk),
        )
        for j, (bits, piece) in enumerate(chunk):
            low, high = batch.offsets[j : j + 2]
            look = options[bits, piece]
            ids = (
                np.flatnonzero(
                    (batch.moves[low:high, 4] == spin)
                    & np.all(
                        batch.effects[low:high]
                        == [before_bank + 1, before_combo + 1, lines, attack, 0],
                        axis=1,
                    )
                )
                + low
            )
            for slot in ids:
                result = compact(batch.boards[slot])
                if result not in look:
                    continue
                move = native_step(batch, slot)
                for tail in look[result]:
                    word = (piece, *tail.get("word", ()))
                    key = bits, word
                    if key in plans:
                        continue
                    plans[key] = dict(
                        bits=bits,
                        word=word,
                        steps=[move, *tail.get("steps", [])],
                        origin=tail.get("origin", tail),
                    )
    stats["physical"] = len(plans)
    ranked = sorted(
        plans,
        key=lambda k: (
            guide.plan_rank(k) if guide is not None else (),
            board_height(k[0]),
            ordinal("charged-combo-beam-v1", depth, k[0], k[1]),
        ),
    )
    chosen = []
    groups = Counter()
    for key in ranked:
        if groups[key[1]] < (WIDTH if depth >= 3 else 40):
            chosen.append(plans[key])
            groups[key[1]] += 1
        if len(chosen) == WIDTH:
            break
    stats["kept"] = len(chosen)
    stats["kept_words"] = len(groups)
    return chosen, stats


def mine(args):
    source = read(args.source)
    if digest(args.source) != read(args.verified)["inputs"]["actual"]:
        raise ValueError("Use the pinned discovery trace")
    engine = load_rollout()
    frontier = endpoints(source)
    used = list(frontier)
    metrics = []
    goal = ((1, 3, 1),) * 5 + ((3, 2, 14),) if args.single_t_triple else GOAL
    for depth in range(len(goal) - 1, -1, -1):
        frontier, stats = native_layer(engine, frontier, depth, goal)
        metrics.append(dict(depth=depth, **stats))
        print(depth, stats, flush=True)
        if not frontier:
            break
    result = frontier if metrics[-1]["depth"] == 0 else []
    for row in result:
        board = full(row["bits"])
        row["stock"] = stock(board)
        row["holes"] = fast_holes(tuple(board))
        row["height"] = board_height(row["bits"])
    output(
        args.out,
        dict(
            source_sha256=digest(args.source),
            endpoints=used,
            depth_metrics=metrics,
            motifs=result,
            **({"goal": goal} if args.single_t_triple else {}),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("verified", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--single-t-triple",
        action="store_true",
        help="Require five difficult non-T singles followed by one full T-spin triple.",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh artifact")
    mine(args)


if __name__ == "__main__":
    main()
