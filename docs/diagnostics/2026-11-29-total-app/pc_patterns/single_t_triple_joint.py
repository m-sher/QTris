"""Test native arming reachability for every surviving public bag inventory class."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from chain_audit import shapes_and_kicks
from combo_refill_motif import board_height, compact, full
from combo_refill_play import (
    ALL,
    burst,
    current_mask,
    extend,
    natural_origins,
    public_previews,
    reset_verify,
    supply_matches,
)
from known_book_keycheck import core
from mcts_pc_options import ledger
from pc10_early_pc5 import output, read
from public_streak_teacher import native_step
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_tile_order import covers
from single_t_triple_arming import PREVIEW, configure
from single_t_triple_inventory import UNIT, bag_inventory, piece_types


def joint(engine, root, target, option, known, mask, cap, terminal=None, cover=covers):
    start, bank = root["bits"], root["bank"]
    needed, end_mask = option["hold"], option["remainder"]
    top = board_height(target)
    locks = (target.bit_count() - root["stock"]) // 4
    ending = target if terminal is None else terminal[0]
    forbidden = np.array(full(target), dtype=np.uint16) ^ 1023
    end_rows = np.array(full(ending), dtype=np.uint16)
    visits, capped = 0, False
    counters = Counter()

    @lru_cache(maxsize=None)
    def visit(board, held, remaining, supply, at):
        nonlocal visits, capped
        remaining = remaining or ALL
        if at == locks:
            return (
                ((), ())
                if board == ending and held == needed and remaining == end_mask
                else None
            )
        if visits >= cap:
            capped = True
            return None
        if not cover(target ^ board, supply, top):
            counters["static_residual"] += 1
            return None
        if at >= PREVIEW and (
            supply + UNIT[needed] - UNIT[held],
            end_mask,
        ) not in bag_inventory(remaining, locks - at):
            counters["bag_residual"] += 1
            return None
        visits += 1
        active = [known[at]] if at < len(known) else piece_types(remaining)
        if any(not remaining & (1 << (p - 1)) for p in active):
            raise ValueError("Protected public tape violates its bag phase")
        combo = root["combo"] if at == 0 else -1
        final = terminal is not None and at == locks - 1
        batch = engine.enumerate(
            [full(board)] * len(active),
            [[p, held, 1, 1, 1, 1, 1] for p in active],
            [bank] * len(active),
            [combo] * len(active),
        )
        if final:
            _, rows, spin = terminal
            eligible = (
                np.all(batch.boards == end_rows, axis=1)
                & np.all(batch.effects[:, :3] == [bank + 1, combo + 1, rows], axis=1)
                & (batch.effects[:, -1] == 0)
            )
            if spin:
                eligible &= batch.moves[:, 4] == spin
        else:
            eligible = np.all(batch.boards & forbidden == 0, axis=1) & np.all(
                batch.effects == [bank, -1, 0, 0, 0], axis=1
            )
        for a, card in enumerate(active):
            seen = set()
            lo, hi = batch.offsets[a : a + 2]
            for i in np.flatnonzero(eligible[lo:hi]) + lo:
                after = compact(batch.boards[i])
                kind = held if batch.moves[i, 0] else card
                if final and terminal[2] and kind != 6:
                    continue
                next_hold = int(batch.next_pieces[i, 1])
                unit = UNIT[kind]
                key = (after, next_hold, kind)
                if key in seen or not supply & (15 * unit):
                    continue
                seen.add(key)
                counters["physical_subset_child"] += 1
                rest = visit(
                    after,
                    next_hold,
                    remaining ^ (1 << (card - 1)),
                    supply - unit,
                    at + 1,
                )
                if rest is not None:
                    path, raw = rest
                    return (native_step(batch, i), *path), (card, *raw)
        return None

    result = visit(start, root["hold"], mask, option["stock"] - UNIT[needed], 0)
    return dict(
        status="witness" if result is not None else "cap" if capped else "exhausted",
        paths=result,
        nodes=visits,
        **counters,
    )


def run(args):
    report = read(args.inventory)
    if report["sources"][args.motifs.name] != digest(args.motifs):
        raise ValueError("The prior inventory catalog changed")
    catalog, goal = configure(args.motifs)
    catalog = dict(catalog)
    engine, env, rules = load_rollout(), core(), shapes_and_kicks()
    all_cases, witnesses = [], []
    for trace in args.traces:
        if report["sources"][trace.name] != digest(trace):
            raise ValueError("The prior inventory trace changed")
        states = natural_origins(read(trace))
        source = report["mature"][trace.name]
        for item in source["feasible"]:
            root, target = item["origin"], item["target"]
            seed, cursor = root["seed"], root["cursor"]
            events, tape, roots = states[seed]
            if root not in roots:
                raise ValueError("Inventory origin differs from reconstructed root")
            prefix, known = tape[:cursor], tape[cursor : cursor + PREVIEW]
            for option in item["options"]:
                case = joint(
                    engine,
                    root,
                    target,
                    option,
                    known,
                    current_mask(prefix),
                    args.node_cap,
                )
                record = dict(
                    origin=root,
                    trace=trace.name,
                    target=target,
                    option=option,
                    known=known,
                    **case,
                )
                all_cases.append(record)
                print(
                    trace.name,
                    seed,
                    root["index"] + 1,
                    case["status"],
                    case["nodes"],
                    flush=True,
                )
                if not case["paths"]:
                    continue
                setup, draws = case["paths"]
                spent = (*prefix, *draws)
                held = setup[-1]["hold"] if setup else root["hold"]
                plan = None
                for shown in public_previews(spent):
                    if shown[: len(option["fixed"])] != tuple(option["fixed"]):
                        continue
                    if not any(
                        supply_matches(w, shown, held) for w, _ in catalog[target]
                    ):
                        continue
                    plan = burst(
                        engine,
                        full(target),
                        shown,
                        held,
                        root["bank"],
                        -1 if setup else root["combo"],
                        catalog[target],
                        goal=goal,
                    )
                    if plan:
                        break
                if not plan:
                    raise ValueError(
                        "Inventory-qualified legal burst has no native witness"
                    )
                hidden = extend(
                    (*spent, *shown),
                    40,
                    "single-t-triple-joint-v1",
                    (seed, target, cursor),
                )
                raw = (*draws, *shown, *hidden)
                if raw[:PREVIEW] != known:
                    raise ValueError("Witness changes an already-visible piece")
                played = [*events[: root["index"]], *setup, *plan]
                verified = reset_verify(env, root, prefix, raw, played, rules)
                witnesses.append(
                    dict(
                        **record,
                        raw=raw,
                        burst=plan,
                        checked=verified,
                        ledger=ledger([*setup, *plan], root["bank"]),
                    )
                )
    counts = Counter(case["status"] for case in all_cases)
    output(
        args.out,
        dict(
            inventory_sha256=digest(args.inventory),
            node_cap=args.node_cap,
            counts=counts,
            cases=all_cases,
            witnesses=witnesses,
        ),
    )
    print(counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("motifs", "inventory", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--node-cap", type=int, default=4000)
    args = parser.parse_args()
    if args.out.exists() or args.node_cap < 1:
        parser.error("Expected a fresh output path and a positive node cap")
    run(args)


if __name__ == "__main__":
    main()
