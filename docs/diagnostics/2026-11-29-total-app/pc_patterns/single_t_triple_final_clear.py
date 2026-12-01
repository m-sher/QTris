"""Try a preserving single or full T-spin double before the single-T combo."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from chain_audit import shapes_and_kicks
from combo_refill_motif import board_height, full, insert, tile_groups
from combo_refill_play import (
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
from retro_boundary_hold_value import ordinal
from empty_pc5 import possible_spin
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_tile_order import covers
from single_t_arming_cover import fast_cover
from single_t_triple_arming import PREVIEW, configure
from single_t_triple_inventory import (
    check_inventory,
    components_fit,
    masks_from_root,
)
from single_t_triple_joint import joint


LIMITS = {1: 14, 2: 19}
TINY_EXIT = {4, 12}


def lifted_catalog(source, rows):
    buckets = defaultdict(list)
    t_cuts = tile_groups(2, 2) if rows == 2 else None
    for target, known in source:
        height = board_height(target)
        cuts = (
            [(j,) for j in range(height + 1)]
            if rows == 1
            else [cut for cut in t_cuts if cut[-1] <= height + 1]
        )
        for cut in cuts:
            lifted = insert(target, cut)
            if lifted is not None:
                t_tiles = (
                    tuple(
                        tile.occupancy
                        for tile, _ in t_cuts[cut]
                        if lifted & tile.occupancy == tile.occupancy
                        and possible_spin(lifted ^ tile.occupancy, tile)
                    )
                    if t_cuts is not None
                    else ()
                )
                if t_cuts is not None and not t_tiles:
                    continue
                buckets[lifted.bit_count()].append((target, lifted, known, t_tiles))
    return {k: tuple(v) for k, v in buckets.items()}


def scan(trace, targets, rows, cover):
    origins = natural_origins(read(trace), scored=True)
    recorded, stats = [], Counter()
    cap = LIMITS[rows]
    for seed, (_, tape, roots) in origins.items():
        for root in roots:
            cells, board = root["stock"], root["bits"]
            if rows == 2 and cells not in TINY_EXIT:
                continue
            viable = [
                (n, bucket)
                for size, bucket in targets.items()
                if 1 <= (n := (size - cells) // 4) <= cap
                and (size - cells) % 4 == 0
                and (rows == 1 or n == LIMITS[2])
            ]
            if not viable:
                continue
            stats["roots"] += 1
            cursor = root["cursor"]
            for n, bucket in viable:
                possible = masks_from_root(tape, cursor, root["hold"], n)
                for target, lifted, traits, t_tiles in bucket:
                    if board & ~lifted:
                        continue
                    stats["lifted_subset_pairs"] += 1
                    gaps = lifted ^ board
                    if not components_fit(gaps):
                        continue
                    stats["component_pairs"] += 1
                    options = check_inventory(
                        lifted,
                        gaps,
                        traits,
                        possible,
                        stats,
                        t_tiles=t_tiles,
                        cover=cover,
                    )
                    for option in options:
                        stats["last_clear_classes"] += 1
                        recorded.append(
                            dict(
                                root=root,
                                target=target,
                                lifted=lifted,
                                locks=n,
                                option=option,
                            )
                        )
        print(trace.name, rows, seed, stats, flush=True)
    return recorded, stats, origins


def play_witness(
    root, prefix, known, setup, draws, target, traits, goal, environment, engine, rules
):
    spent = (*prefix, *draws)
    bank, combo = setup[-1]["effect"][:2]
    reserve = setup[-1]["hold"]
    for shown in public_previews(spent):
        if not any(supply_matches(word, shown, reserve) for word, _ in traits):
            continue
        plan = burst(
            engine,
            full(target),
            shown,
            reserve,
            bank,
            combo,
            traits,
            goal=goal,
            carry_combo=True,
        )
        if not plan:
            continue
        hidden = extend(
            (*spent, *shown), 40, "single-t-final-clear-v1", (root["seed"], target)
        )
        raw = (*draws, *shown, *hidden)
        if raw[:PREVIEW] == known:
            return plan, raw
    raise ValueError("Key-reachable setup has no matching public burst preview")


def prove(
    records,
    stats,
    origins,
    rows,
    catalog,
    goal,
    environment,
    engine,
    rules,
    args,
    cover,
):
    cases, witnesses = [], []
    for item in sorted(
        records,
        key=lambda r: (
            r["locks"],
            ordinal(
                "single-t-last-clear-v1",
                rows,
                r["root"]["seed"],
                r["root"]["index"],
                r["lifted"],
                r["option"],
            ),
        ),
    ):
        if len(cases) >= args.native_class_cap:
            break
        root, target, lifting, option = (
            item[k] for k in ("root", "target", "lifted", "option")
        )
        events, tape, _ = origins[root["seed"]]
        cursor = root["cursor"]
        prefix, known = tape[:cursor], tape[cursor : cursor + PREVIEW]
        state = joint(
            engine,
            root,
            lifting,
            option,
            known,
            current_mask(prefix),
            args.node_cap,
            terminal=(target, rows, 2 if rows == 2 else 0),
            cover=cover,
        )
        cases.append(dict(**item, **state))
        stats[f"native_{state['status']}"] += 1
        stats["native_nodes"] += state["nodes"]
        if len(cases) % 25 == 0:
            print("checked native", rows, len(cases), "of", len(records), flush=True)
        if not state["paths"]:
            continue
        setup, draws = state["paths"]
        path, raw = play_witness(
            root,
            prefix,
            known,
            setup,
            draws,
            target,
            catalog[target],
            goal,
            environment,
            engine,
            rules,
        )
        checked = reset_verify(
            environment,
            root,
            prefix,
            raw,
            [*events[: root["index"]], *setup, *path],
            rules,
        )
        stats["independent_key_locks"] += checked
        payoff = ledger([*setup, *path], root["bank"])
        witnesses.append(
            dict(
                **item,
                setup=setup,
                burst=path,
                raw=raw,
                checked=checked,
                ledger=payoff,
                equal_stock=payoff["ending_cells"] == root["stock"],
            )
        )
        print("witness", rows, root["seed"], root["index"] + 1, payoff, flush=True)
    stats["unqueried_native_classes"] = len(records) - len(cases)
    print("completed native", rows, stats, flush=True)
    return dict(counts=stats, static=records, native=cases, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motifs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--native-class-cap", type=int, default=512)
    parser.add_argument("--node-cap", type=int, default=4000)
    parser.add_argument("--cover-library", type=Path)
    parser.add_argument("--rows", type=int, choices=(1, 2), nargs="+", default=(1, 2))
    args = parser.parse_args()
    if args.out.exists() or args.node_cap < 1 or args.native_class_cap < 0:
        parser.error("Choose a fresh output and valid work caps")
    catalog, goal = configure(args.motifs)
    cover = fast_cover(args.cover_library) if args.cover_library else covers
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    results = {}
    for rows in args.rows:
        targets = lifted_catalog(catalog, rows)
        branch = results[rows] = {}
        for trace in args.traces:
            records, stats, origins = scan(trace, targets, rows, cover)
            branch[trace.name] = prove(
                records,
                stats,
                origins,
                rows,
                dict(catalog),
                goal,
                environment,
                engine,
                rules,
                args,
                cover,
            )
    output(
        args.out,
        dict(
            inputs={p.name: digest(p) for p in (args.motifs, *args.traces)},
            cover_library_sha256=digest(args.cover_library)
            if args.cover_library
            else None,
            max_setup=LIMITS,
            native_class_cap=args.native_class_cap,
            node_cap=args.node_cap,
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
