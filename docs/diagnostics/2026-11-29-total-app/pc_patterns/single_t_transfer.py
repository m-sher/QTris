"""Replay single-T bursts and test equal-stock transfers to any next armed board."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from combo_refill_play import (
    board_height,
    burst,
    compact,
    core,
    digest,
    extend,
    fill,
    fixture,
    full,
    load_rollout,
    output,
    read,
    replay,
    shapes_and_kicks,
    stock_refill,
    supply_covers,
    supply_matches,
)
from retro_tile_order import covers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--next-catalog", type=Path)
    args = parser.parse_args()
    catalog = read(args.catalog)
    goal = catalog["goal"]
    successor = read(args.next_catalog) if args.next_catalog else catalog
    next_goal = successor["goal"]

    def accounting(recipe):
        spent = 10 * sum(step[0] for step in recipe) - 4 * len(recipe)
        assert spent % 4 == 0 and len(recipe) <= 6
        return spent // 4, sum(step[2] + 1 for step in recipe)

    restore, credit1 = accounting(goal)
    bridge_locks, credit2 = accounting(next_goal)
    by_board = defaultdict(list)
    exits = defaultdict(list)
    for row in catalog["motifs"]:
        exits[compact(row["steps"][-1]["board"])].append(row)
    for row in successor["motifs"]:
        by_board[row["bits"]].append((tuple(row["word"]), row["steps"]))
    generous = sum(14 << (4 * i) for i in range(7))
    destinations = {
        end: [
            target
            for target in by_board
            if not end & ~target
            and (target ^ end).bit_count() == 4 * bridge_locks
            and covers(target ^ end, generous, board_height(target))
        ]
        for end in exits
    }
    engine, env, rules = load_rollout(), core(), shapes_and_kicks()
    rows = []
    for end, candidates in sorted(exits.items()):
        # Sample independently of second-burst score and future draws.
        rng = Random(f"single-t-transfer-v1/{end}")
        for row in rng.sample(candidates, min(6, len(candidates))):
            first = row["bits"]
            word = tuple(row["word"])
            initial = None
            for _ in range(12000):
                prior = rng.sample(range(1, 8), rng.randrange(7))
                held = rng.randrange(1, 8)
                shown = extend(prior, 6, "single-t-initial", (rng.getrandbits(64),))[:6]
                if supply_matches(word, shown, held):
                    initial = burst(
                        engine,
                        full(first),
                        shown,
                        held,
                        4,
                        -1,
                        [(word, row["steps"])],
                        goal,
                    )
                    if initial:
                        break
            if not initial:
                rows.append(dict(origin=first, end=end, initial=False))
                continue
            box = initial[-1]
            assert compact(box["board"]) == end
            for trial in range(8):
                raw = (
                    *shown,
                    *extend(
                        [*prior, *shown], 45, "single-t-cross-refill", (first, trial)
                    ),
                )
                refill, later = raw[len(goal) :], raw[len(goal) + bridge_locks :]
                baseline = stock_refill(engine, box, refill, restore)
                baseline_trace = [*initial, *(baseline or [])]
                checked = replay(
                    env,
                    515173,
                    fixture(raw, held, 4, -1),
                    raw,
                    baseline_trace,
                    full(first),
                    rules,
                )
                credit = (
                    sum(s["effect"][3] for s in baseline_trace)
                    + baseline_trace[-1]["effect"][0]
                    - 4
                )
                assert credit == credit1 and checked == len(goal) + (
                    restore if baseline else 0
                )
                counters = Counter()
                winners = []
                for target in destinations[end]:
                    if not supply_covers(
                        target ^ end,
                        refill[:bridge_locks],
                        box["hold"],
                        range(1, 8),
                        board_height(target),
                    ):
                        continue
                    counters["inventory_covers"] += 1
                    allowed = {
                        h
                        for h in range(1, 8)
                        if any(
                            supply_matches(w, later[: len(next_goal)], h)
                            for w, _ in by_board[target]
                        )
                    }
                    if not allowed or not supply_covers(
                        target ^ end,
                        refill[:bridge_locks],
                        box["hold"],
                        allowed,
                        board_height(target),
                    ):
                        continue
                    bridge, status, _ = fill(
                        engine,
                        end,
                        target,
                        refill,
                        box["hold"],
                        *box["effect"][:2],
                        allowed,
                    )
                    counters[status] += 1
                    if bridge is None:
                        continue
                    fixed = bridge[-1]
                    second = burst(
                        engine,
                        full(target),
                        later,
                        fixed["hold"],
                        *fixed["effect"][:2],
                        by_board[target],
                        next_goal,
                    )
                    assert second is not None
                    final = stock_refill(
                        engine, second[-1], later[len(next_goal) :], restore
                    )
                    sequence = [*initial, *bridge, *second, *(final or [])]
                    verified = replay(
                        env,
                        515173,
                        fixture(raw, held, 4, -1),
                        raw,
                        sequence,
                        full(first),
                        rules,
                    )
                    assert (
                        sum(s["effect"][3] for s in sequence)
                        + sequence[-1]["effect"][0]
                        - 4
                        == credit1 + credit2
                    )
                    winners.append(
                        dict(
                            target=target,
                            locks=verified,
                            keys=[s["keys"] for s in sequence],
                        )
                    )
                rows.append(
                    dict(
                        origin=first,
                        end=end,
                        initial=True,
                        trial=trial,
                        prior=prior,
                        raw=raw,
                        hold=held,
                        initial_word=word,
                        baseline_locks=checked,
                        counts=dict(counters),
                        witnesses=winners,
                    )
                )
    output(
        args.output,
        dict(
            catalog_sha256=digest(args.catalog),
            **(
                {"successor_sha256": digest(args.next_catalog)}
                if args.next_catalog
                else {}
            ),
            exits=len(exits),
            destinations={str(k): len(v) for k, v in destinations.items()},
            rows=rows,
        ),
    )
    print(
        "rows",
        len(rows),
        "staged simulations",
        sum(r["initial"] for r in rows),
        "transfers",
        sum(bool(r.get("witnesses")) for r in rows),
    )


if __name__ == "__main__":
    main()
