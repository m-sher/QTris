"""Find lawful reset and mature-prefix routes into the six-lock single-T combo."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from chain_audit import PIECES, score, seed_draws, shapes_and_kicks
from combo_refill_motif import board_height, compact, full
from combo_refill_play import (
    burst,
    extend,
    fill,
    natural_origins,
    reset_verify,
    supply_covers,
    supply_matches,
)
from known_book_keycheck import core
from mcts_pc_options import ledger
from pc10_early_pc5 import output, read
from public_streak_teacher import native_step, piece_queue
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_tile_order import covers


MAX_MATURE_SETUP = 14
RESET_NODE_CAP = 4_000
BAGS = 7
PREVIEW = 6


def configure(path):
    collection = read(path)
    goal = collection["goal"]
    if (
        len(goal) != 6
        or [g[:2] for g in goal] != [[1, 3]] * 5 + [[3, 2]]
        or sum(g[2] for g in goal) != 19
    ):
        raise ValueError("Expected five difficult singles followed by a full T triple")
    groups = defaultdict(list)
    for m in collection["motifs"]:
        word = tuple(m["word"])
        if word.count(6) != 1 or word[-1] != 6 or len(m["steps"]) != PREVIEW:
            raise ValueError("Template used a different played word or horizon")
        groups[m["bits"]].append((word, m["steps"]))
    return sorted(groups.items(), key=lambda x: (x[0].bit_count(), x[0])), goal


def endings(raw, shown, holding, traits):
    reserves = set(raw)
    if holding:
        reserves.add(holding)
    return frozenset(
        h for h in reserves if any(supply_matches(word, shown, h) for word, _ in traits)
    )


def cursor_tapes(source_tape, cursor, worlds, tag):
    fixed, observed = source_tape[:cursor], source_tape[cursor : cursor + PREVIEW]
    yield source_tape[cursor:]
    for w in range(1, worlds):
        yield (
            *observed,
            *extend((*fixed, *observed), 40, "single-t-triple-arm-v1", (*tag, w)),
        )


def mature(args, catalog, goal, engine, env, rules):
    stats, cases, witness = Counter(), [], []
    for trace in args.traces:
        group = Counter()
        origins = natural_origins(read(trace))
        for seed, (prefix_steps, source_tape, positions) in origins.items():
            for root in positions:
                group["roots"] += 1
                board, cells = root["bits"], root["stock"]
                cursor, reserve = root["cursor"], root["hold"]
                candidates = [
                    (target, traits, gap // 4)
                    for target, traits in catalog
                    if board & ~target == 0
                    and 0 <= (gap := target.bit_count() - cells) <= 4 * MAX_MATURE_SETUP
                    and gap % 4 == 0
                ]
                group["subset_pairs"] += len(candidates)
                if not candidates:
                    continue
                group["roots_with_subset_pair"] += 1
                for w, raw in enumerate(
                    cursor_tapes(
                        source_tape,
                        cursor,
                        args.worlds,
                        (trace.name, seed, root["index"]),
                    )
                ):
                    for target, traits, n in candidates:
                        group["tape_pairs"] += 1
                        shown = raw[n : n + PREVIEW]
                        possible = endings(raw[:n], shown, reserve, traits)
                        if not possible:
                            group["word_impossible"] += 1
                            continue
                        if not supply_covers(
                            target ^ board,
                            raw[:n],
                            reserve,
                            possible,
                            board_height(target),
                        ):
                            group["static_impossible"] += 1
                            continue
                        group["native_calls"] += 1
                        route, status, visited = fill(
                            engine,
                            board,
                            target,
                            raw,
                            reserve,
                            root["bank"],
                            root["combo"],
                            possible,
                        )
                        case = dict(
                            trace=trace.name,
                            seed=seed,
                            lock=root["index"] + 1,
                            world=w,
                            target=target,
                            setup_length=n,
                            nodes=visited,
                            status=status,
                        )
                        cases.append(case)
                        group[f"native_{status}"] += 1
                        group["native_nodes"] += visited
                        if route is None:
                            continue
                        held = route[-1]["hold"] if route else reserve
                        combo = -1 if route else root["combo"]
                        line = burst(
                            engine,
                            full(target),
                            shown,
                            held,
                            root["bank"],
                            combo,
                            traits,
                            goal=goal,
                        )
                        if line is None:
                            raise ValueError(
                                "Armed preview contradicts a verified burst"
                            )
                        recorded = prefix_steps[: root["index"]]
                        replayed = reset_verify(
                            env,
                            root,
                            source_tape[:cursor],
                            raw,
                            [*recorded, *route, *line],
                            rules,
                        )
                        group["verified_locks"] += replayed
                        summary = ledger([*route, *line], root["bank"])
                        witness.append(
                            dict(
                                **case,
                                origin=root,
                                raw=raw,
                                setup=route,
                                burst=line,
                                ledger=summary,
                                verified_locks=replayed,
                                setup_draws_all_displayed=n <= PREVIEW,
                            )
                        )
                        print(
                            "mature witness",
                            trace.name,
                            seed,
                            root["index"],
                            n,
                            flush=True,
                        )
        stats[trace.name] = dict(group)
        print(trace.name, group, flush=True)
    return dict(counts=stats, cases=cases, witnesses=witness)


def stock(raw, hold):
    counts = Counter(raw)
    if hold:
        counts[hold] += 1
    return sum(count << (4 * (p - 1)) for p, count in counts.items())


def reset_stock_fits(target, a_stock, needed, top):
    return any(
        a_stock & (15 << (4 * (h - 1)))
        and covers(target, a_stock - (1 << (4 * (h - 1))), top)
        for h in needed
    )


def from_empty(engine, target, raw, possible):
    locks, top = target.bit_count() // 4, board_height(target)
    visits, stopped = 0, False

    @lru_cache(maxsize=RESET_NODE_CAP)
    def search(board, cursor, held, at):
        nonlocal visits, stopped
        if at == locks:
            return () if board == target and held in possible else None
        if visits >= RESET_NODE_CAP:
            stopped = True
            return None
        supply = stock(raw[cursor : locks + 1], held)
        if not reset_stock_fits(target ^ board, supply, possible, top):
            return None
        visits += 1
        batch = engine.enumerate(
            [full(board)],
            [piece_queue(raw[cursor : cursor + PREVIEW], held)],
            [-1],
            [-1],
        )
        outcomes = set()
        for i in np.flatnonzero(np.all(batch.effects == [-1, -1, 0, 0, 0], axis=1)):
            after = compact(batch.boards[i])
            next_hold = int(batch.next_pieces[i, 1])
            if after & ~target or (after, next_hold) in outcomes:
                continue
            outcomes.add((after, next_hold))
            used = 1 + int(not held and batch.moves[i, 0])
            rest = search(after, cursor + used, next_hold, at + 1)
            if rest is not None:
                return (native_step(batch, i), *rest)
        return None

    path = search(0, 0, 0, 0)
    return (
        path,
        "witness" if path is not None else "cap" if stopped else "exhausted",
        visits,
    )


def opening_goal(goal):
    bank = combo = -1
    actual = []
    for lines, spin, _ in goal:
        bank, combo, attack = score(lines, spin, False, bank, combo)[0]
        actual.append((lines, spin, attack))
    return actual


def reset(args, catalog, goal, engine, env, rules):
    stats, witness, cases = Counter(), [], []
    for seed in range(args.reset_seed, args.reset_seed + args.reset_count):
        raw = tuple(map(PIECES.index, seed_draws(seed, 55)))
        stats["seeds"] += 1
        for target, traits in catalog:
            n = target.bit_count() // 4
            shown = raw[n + 1 : n + 1 + PREVIEW]
            possible = endings(raw[: n + 1], shown, 0, traits)
            stats["pairs"] += 1
            if not possible:
                stats["word_impossible"] += 1
                continue
            if not reset_stock_fits(
                target, stock(raw[: n + 1], 0), possible, board_height(target)
            ):
                stats["static_impossible"] += 1
                continue
            stats["native_calls"] += 1
            route, status, visited = from_empty(engine, target, raw, possible)
            case = dict(
                seed=seed, target=target, setup_length=n, nodes=visited, status=status
            )
            cases.append(case)
            stats[f"native_{status}"] += 1
            stats["native_nodes"] += visited
            if route is None:
                continue
            held = route[-1]["hold"]
            line = burst(
                engine,
                full(target),
                shown,
                held,
                -1,
                -1,
                traits,
                goal=opening_goal(goal),
            )
            if line is None:
                raise ValueError("Legal cold hold and word failed its exact keys")
            replayed = reset_verify(
                env, {"seed": seed}, (), raw, [*route, *line], rules
            )
            stats["verified_locks"] += replayed
            witness.append(
                dict(
                    **case,
                    raw=raw,
                    setup=route,
                    burst=line,
                    ledger=ledger([*route, *line], -1),
                    verified_locks=replayed,
                )
            )
            print("reset witness", seed, n, flush=True)
        if stats["seeds"] % BAGS == 0:
            print("reset", stats, flush=True)
    return dict(counts=stats, cases=cases, witnesses=witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motifs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traces", type=Path, nargs="*")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--reset-seed", type=int, default=218721447)
    parser.add_argument("--reset-count", type=int, default=28)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output")
    if args.worlds <= 0 or args.reset_count < 0:
        parser.error(
            "Expected a positive number of mature worlds and nonnegative resets"
        )
    catalog, goal = configure(args.motifs)
    engine, env, rules = load_rollout(), core(), shapes_and_kicks()
    result = dict(
        inputs={p.name: digest(p) for p in (args.motifs, *args.traces)},
        geometries=len(catalog),
        mature_setup_cap=MAX_MATURE_SETUP,
        mature_worlds=args.worlds,
        reset_seed=args.reset_seed,
        reset_count=args.reset_count,
        reset_node_cap=RESET_NODE_CAP,
        mature=mature(args, catalog, goal, engine, env, rules),
        reset=reset(args, catalog, goal, engine, env, rules),
    )
    output(args.out, result)


if __name__ == "__main__":
    main()
