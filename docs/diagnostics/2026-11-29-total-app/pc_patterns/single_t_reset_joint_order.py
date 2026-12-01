"""Search a reset inventory class with lawful draws and real empty-hold transitions."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from chain_audit import shapes_and_kicks
from combo_refill_motif import board_height, compact, full
from combo_refill_play import ALL, burst, extend, public_previews, reset_verify
from known_book_keycheck import core
from mcts_pc_options import ledger
from pc10_early_pc5 import output, read
from public_streak_teacher import native_step
from retro_reentry import load_rollout
from retro_retile_closure import digest
from single_t_arming_cover import fast_cover
from single_t_triple_arming import configure, opening_goal
from single_t_triple_inventory import UNIT, bag_inventory, piece_types


def offered(raw_mask, held):
    for active in piece_types(raw_mask):
        after = raw_mask ^ (1 << (active - 1))
        yield (active,), after, False if not held else None
        if not held:
            after = after or ALL
            for next_active in piece_types(after):
                yield (active, next_active), after ^ (1 << (next_active - 1)), True


def ordered(engine, target, option, cover, cap):
    n = target.bit_count() // 4
    need, end = option["hold"], option["remainder"]
    top = board_height(target)
    forbidden = np.array(full(target), dtype=np.uint16) ^ 1023
    stats = Counter()
    stopped = False

    @lru_cache(maxsize=None)
    def search(board, held, mask, stock, played):
        nonlocal stopped
        mask = mask or ALL
        if played == n:
            return (
                ((), ()) if board == target and held == need and mask == end else None
            )
        if stats["nodes"] >= cap:
            stopped = True
            return None
        raw_need = stock + UNIT[need] - UNIT[held]
        if (raw_need, end) not in bag_inventory(mask, n - played + (not held)):
            stats["bag_rejected"] += 1
            return None
        if not cover(target ^ board, stock, top):
            stats["cover_rejected"] += 1
            return None
        requests = [
            (raw, after, action)
            for raw, after, action in offered(mask, held)
            if all(raw_need & (15 * UNIT[card]) for card in raw)
        ]
        stats["nodes"] += 1
        if not requests:
            return None
        pieces = [
            [raw[0], held, *raw[1:], *([1] * (6 - len(raw)))] for raw, _, _ in requests
        ]
        batch = engine.enumerate(
            [full(board)] * len(pieces), pieces, [-1] * len(pieces), [-1] * len(pieces)
        )
        allowed = np.all(batch.boards & forbidden == 0, axis=1) & np.all(
            batch.effects == [-1, -1, 0, 0, 0], axis=1
        )
        for i, (raw, mask_after, swap) in enumerate(requests):
            lo, hi = batch.offsets[i : i + 2]
            indices = np.flatnonzero(allowed[lo:hi]) + lo
            if swap is not None:
                indices = indices[batch.moves[indices, 0] == swap]
            for slot in indices:
                used_hold = bool(batch.moves[slot, 0])
                kind = (held or raw[1]) if used_hold else raw[0]
                if not stock & (15 * UNIT[kind]):
                    continue
                post = compact(batch.boards[slot])
                reserve = int(batch.next_pieces[slot, 1])
                suffix = search(
                    post, reserve, mask_after, stock - UNIT[kind], played + 1
                )
                if suffix is not None:
                    path, draws = suffix
                    return (native_step(batch, slot), *path), (*raw, *draws)
        return None

    paths = search(0, 0, ALL, option["stock"] - UNIT[need], 0)
    return dict(
        paths=paths,
        status="witness" if paths is not None else "cap" if stopped else "exhausted",
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("motifs", "inventory", "cover_library", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--node-cap", type=int, default=20_000)
    args = parser.parse_args()
    if args.out.exists() or args.node_cap <= 0:
        parser.error("Choose a fresh output and positive node cap")
    inventory = read(args.inventory)
    if inventory["sources"][args.motifs.name] != digest(args.motifs):
        raise ValueError("Incompatible motif inventory")
    catalog, goal = configure(args.motifs)
    catalog = dict(catalog)
    cover, engine, environment, rules = (
        fast_cover(args.cover_library),
        load_rollout(),
        core(),
        shapes_and_kicks(),
    )
    cases = []
    for row in inventory["reset"]["feasible"]:
        target = row["target"]
        for option in row["options"]:
            if not option["hold"]:
                raise ValueError("The reset search expects occupied ending hold")
            result = dict(
                target=target,
                option=option,
                **ordered(engine, target, option, cover, args.node_cap),
            )
            if result["paths"]:
                setup, spent = result["paths"]
                held = option["hold"]
                for visible in public_previews(spent):
                    path = burst(
                        engine,
                        full(target),
                        visible,
                        held,
                        -1,
                        -1,
                        catalog[target],
                        goal=opening_goal(goal),
                    )
                    if not path:
                        continue
                    raw = (
                        *spent,
                        *visible,
                        *extend(
                            (*spent, *visible), 25, "single-t-reset-joint-v1", (target,)
                        ),
                    )
                    verified = reset_verify(
                        environment, {"seed": 17}, (), raw, [*setup, *path], rules
                    )
                    result.update(
                        raw=raw,
                        burst=path,
                        verified=verified,
                        ledger=ledger([*setup, *path], -1),
                    )
                    break
                if "verified" not in result:
                    raise ValueError("A physical setup has no lawful public burst")
            cases.append(result)
            print(result["status"], result.get("nodes"), flush=True)
    output(
        args.out,
        dict(
            inputs={
                k: digest(getattr(args, k))
                for k in ("motifs", "inventory", "cover_library")
            },
            node_cap=args.node_cap,
            cases=cases,
        ),
    )


if __name__ == "__main__":
    main()
