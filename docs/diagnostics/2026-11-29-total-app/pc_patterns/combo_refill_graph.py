"""Test transfers between distinct armed B2B combo boards on lawful piece streams."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from combo_refill_play import (
    MOTIF_LENGTH,
    board_height,
    burst,
    compact,
    core,
    digest,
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
    parser.add_argument("motifs", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    definitions = read(args.motifs)["motifs"]
    trials = read(args.trials)
    assert trials["motifs_sha256"] == digest(args.motifs)
    paths = defaultdict(list)
    for recipe in definitions:
        paths[recipe["bits"]].append((tuple(recipe["word"]), recipe["steps"]))
    engine, env, rules = load_rollout(), core(), shapes_and_kicks()
    rows = []
    for origin in trials["entries"]:
        first = origin["target"]
        box = origin["burst"][-1]
        exit_bits = compact(box["board"])
        targets = [
            goal
            for goal in paths
            if not (exit_bits & ~goal)
            and (goal ^ exit_bits).bit_count() == 40
            and covers(
                goal ^ exit_bits,
                sum(10 << (4 * i) for i in range(7)),
                board_height(goal),
            )
        ]
        for tail in origin["trails"]:
            raw = tuple(tail["raw"])
            assert tuple(raw[:6]) == tuple(origin["public"])
            refill, later = raw[MOTIF_LENGTH:], raw[MOTIF_LENGTH + 10 :]
            counts = Counter()
            witnesses = []
            for goal in targets:
                allowed = {
                    h
                    for h in range(1, 8)
                    if any(
                        supply_matches(word, later[:MOTIF_LENGTH], h)
                        for word, _ in paths[goal]
                    )
                }
                if not allowed:
                    continue
                counts["second_word"] += 1
                if not supply_covers(
                    goal ^ exit_bits,
                    refill[:10],
                    box["hold"],
                    allowed,
                    board_height(goal),
                ):
                    continue
                counts["cover_and_second_word"] += 1
                bridge, status, _ = fill(
                    engine,
                    exit_bits,
                    goal,
                    refill,
                    box["hold"],
                    *box["effect"][:2],
                    allowed,
                )
                counts[status] += 1
                if bridge is None:
                    continue
                fixed = bridge[-1]
                second = burst(
                    engine,
                    full(goal),
                    later,
                    fixed["hold"],
                    *fixed["effect"][:2],
                    paths[goal],
                )
                assert second is not None
                final = stock_refill(engine, second[-1], later[MOTIF_LENGTH:])
                sequence = [*origin["burst"], *bridge, *second, *(final or [])]
                checked = replay(
                    env,
                    515173,
                    fixture(raw, origin["hold"], 4, -1),
                    raw,
                    sequence,
                    full(first),
                    rules,
                )
                credit = (
                    sum(x["effect"][3] for x in sequence)
                    + sequence[-1]["effect"][0]
                    - 4
                )
                assert credit == 40 and checked == (30 if final else 20)
                witnesses.append(
                    dict(
                        target=goal,
                        locks=checked,
                        credit=credit,
                        keys=[s["keys"] for s in sequence],
                    )
                )
            rows.append(
                dict(
                    origin=first,
                    raw=raw,
                    geometric_targets=len(targets),
                    counts=dict(counts),
                    witnesses=witnesses,
                )
            )
    print(
        "origins, tails, distinct boards, successful tails:",
        len(trials["entries"]),
        len(rows),
        len(paths),
        sum(bool(r["witnesses"]) for r in rows),
    )
    output(
        args.output,
        dict(
            motifs_sha256=digest(args.motifs),
            trials_sha256=digest(args.trials),
            unique_boards=len(paths),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
