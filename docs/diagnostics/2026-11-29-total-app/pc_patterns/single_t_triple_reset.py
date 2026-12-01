"""Test real seeded orders for the reset inventory classes supporting a burst."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from chain_audit import PIECES, seed_draws, shapes_and_kicks
from combo_refill_motif import full
from combo_refill_play import burst, current_mask, reset_verify, supply_matches
from known_book_keycheck import core
from mcts_pc_options import ledger
from pc10_early_pc5 import output, read
from retro_reentry import load_rollout
from retro_retile_closure import digest
from single_t_triple_arming import PREVIEW, configure, from_empty, opening_goal, stock


def run(args):
    prior = read(args.inventory)
    if prior["sources"][args.motifs.name] != digest(args.motifs):
        raise ValueError("The registered inventory and motif catalog differ")
    catalog, goal = configure(args.motifs)
    catalog = dict(catalog)
    options = [
        (r["target"], o) for r in prior["reset"]["feasible"] for o in r["options"]
    ]
    if not options or any(o["hold"] == 0 for _, o in options):
        raise ValueError("Expected reset classes with a filled hold")
    env, engine, rules = core(), load_rollout(), shapes_and_kicks()
    counts, cases, witnesses = Counter(), [], []
    seeds = Random(args.seed).sample(range(1, 2_147_483_647), args.count)
    for seed in seeds:
        raw = tuple(map(PIECES.index, seed_draws(seed, 55)))
        counts["seeds"] += 1
        for target, option in options:
            n = target.bit_count() // 4
            spent = raw[: n + 1]
            if (
                current_mask(spent) != option["remainder"]
                or stock(spent, 0) != option["stock"]
            ):
                continue
            counts["inventory_matched"] += 1
            shown = raw[n + 1 : n + 1 + PREVIEW]
            held = option["hold"]
            if not any(supply_matches(w, shown, held) for w, _ in catalog[target]):
                continue
            counts["word_matched"] += 1
            route, status, visited = from_empty(engine, target, raw, {held})
            counts[f"native_{status}"] += 1
            counts["native_nodes"] += visited
            case = dict(
                seed=seed, target=target, held=held, status=status, nodes=visited
            )
            cases.append(case)
            if route is None:
                continue
            path = burst(
                engine,
                full(target),
                shown,
                held,
                -1,
                -1,
                catalog[target],
                goal=opening_goal(goal),
            )
            if path is None:
                raise ValueError("Constructive reset keys failed the six-visible burst")
            checked = reset_verify(env, case, (), raw, [*route, *path], rules)
            counts["independent_key_locks"] += checked
            witnesses.append(
                dict(
                    **case,
                    raw=raw,
                    setup=route,
                    burst=path,
                    ledger=ledger([*route, *path], -1),
                )
            )
            print("verified reset", seed, ledger([*route, *path], -1), flush=True)
    output(
        args.out,
        dict(
            inputs={p.name: digest(p) for p in (args.motifs, args.inventory)},
            starting_seed=args.seed,
            seed_count=args.count,
            counts=counts,
            cases=cases,
            witnesses=witnesses,
        ),
    )
    print(counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("motifs", "inventory", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--seed", type=int, default=761991)
    parser.add_argument("--count", type=int, default=100_000)
    args = parser.parse_args()
    if args.out.exists() or not 0 < args.count < 2_147_483_646:
        parser.error("Choose a fresh output and positive seed count")
    run(args)


if __name__ == "__main__":
    main()
