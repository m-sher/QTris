"""Search lawful refill orders leading from one executed public burst to another."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from combo_refill_play import (
    ALL,
    board_height,
    burst,
    compact,
    core,
    current_mask,
    digest,
    extend,
    fixture,
    full,
    joint_fill,
    legal_word,
    load_rollout,
    output,
    public_previews,
    read,
    replay,
    shapes_and_kicks,
    stock_refill,
    supply_covers,
    supply_matches,
)
from retro_tile_order import covers


def inventories(mask, locks):
    """Enumerate unordered supplies and exact successor masks for the full refill."""
    initial = [i for i in range(1, 8) if (mask or ALL) & (1 << (i - 1))]
    if locks < len(initial):
        for drawn in combinations(initial, locks):
            yield drawn, (mask or ALL) ^ sum(1 << (i - 1) for i in drawn)
        return
    bags, extra = divmod(locks - len(initial), 7)
    prefix = tuple(initial) + tuple(range(1, 8)) * bags
    for drawn in combinations(range(1, 8), extra):
        yield prefix + drawn, ALL ^ sum(1 << (i - 1) for i in drawn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--node-cap", type=int, default=5000)
    parser.add_argument("--destination-catalog", type=Path)
    args = parser.parse_args()
    catalog, obs = read(args.catalog), read(args.observations)
    assert digest(args.catalog) == obs["catalog_sha256"]
    goal = catalog["goal"]
    assert len(goal) == 6 and sum(s[0] for s in goal) == 8
    paths = defaultdict(list)
    for r in catalog["motifs"]:
        paths[r["bits"]].append((tuple(r["word"]), r["steps"]))
    next_paths = paths
    if args.destination_catalog:
        other = read(args.destination_catalog)
        assert other["goal"] == goal
        next_paths = defaultdict(list)
        for r in other["motifs"]:
            next_paths[r["bits"]].append((tuple(r["word"]), r["steps"]))
    engine, env, rules = load_rollout(), core(), shapes_and_kicks()
    generous = sum(14 << (4 * i) for i in range(7))
    targets = {
        int(end): [
            g
            for g in next_paths
            if not int(end) & ~g
            and (g ^ int(end)).bit_count() == 56
            and covers(g ^ int(end), generous, board_height(g))
        ]
        for end in obs["destinations"]
    }
    seen, contexts = set(), set()
    counts = Counter()
    rows = []
    for row in obs["rows"]:
        if not row["initial"] or row["origin"] in seen:
            continue
        seen.add(row["origin"])
        first, end = row["origin"], row["end"]
        shown = tuple(row["raw"][:6])
        prior = tuple(row["prior"])
        word = tuple(row["initial_word"])
        first_burst = burst(
            engine,
            full(first),
            shown,
            row["hold"],
            4,
            -1,
            [
                (w, s)
                for w, s in paths[first]
                if w == word and compact(s[-1]["board"]) == end
            ],
            goal,
        )
        assert first_burst
        state = first_burst[-1]
        mask = current_mask((*prior, *shown))
        context = end, state["hold"], mask
        if context in contexts:
            continue
        contexts.add(context)
        for target in targets[end]:
            counts["geometric_pairs"] += 1
            words = tuple(w for w, s in next_paths[target])
            for drawn, remainder in inventories(mask, 14):
                allowed = {
                    h
                    for h in range(1, 8)
                    if any(legal_word(w, h, remainder) for w in words)
                }
                if allowed and supply_covers(
                    end ^ target, drawn, state["hold"], allowed, board_height(target)
                ):
                    break
            else:
                counts["impossible_inventory"] += 1
                continue
            witness, status, nodes = joint_fill(
                engine,
                end,
                target,
                state["hold"],
                *state["effect"][:2],
                mask,
                words,
                args.node_cap,
            )
            counts[status] += 1
            result = dict(
                origin=first,
                end=end,
                hold=state["hold"],
                mask=mask,
                target=target,
                status=status,
                nodes=nodes,
            )
            if witness:
                bridge, order = witness
                placed = bridge[-1]
                for window in public_previews((*prior, *shown, *order)):
                    if not any(
                        supply_matches(w, window, placed["hold"]) for w in words
                    ):
                        continue
                    second = burst(
                        engine,
                        full(target),
                        window,
                        placed["hold"],
                        *placed["effect"][:2],
                        next_paths[target],
                        goal,
                    )
                    if second:
                        break
                else:
                    raise AssertionError(
                        "No executable second window for the admitted word"
                    )
                raw = (
                    *shown,
                    *order,
                    *window,
                    *extend(
                        (*prior, *shown, *order, *window),
                        24,
                        "transfer-proof",
                        (first, target),
                    ),
                )
                last = stock_refill(engine, second[-1], raw[26:], 14)
                sequence = [*first_burst, *bridge, *second, *(last or [])]
                assert replay(
                    env,
                    515173,
                    fixture(raw, row["hold"], 4, -1),
                    raw,
                    sequence,
                    full(first),
                    rules,
                ) == len(sequence)
                assert (
                    sum(s["effect"][3] for s in sequence)
                    + sequence[-1]["effect"][0]
                    - 4
                    == 50
                )
                result.update(
                    initial_hold=row["hold"],
                    prior=prior,
                    raw=raw,
                    locks=len(sequence),
                    keys=[s["keys"] for s in sequence],
                )
            rows.append(result)
    output(
        args.out,
        dict(
            source_sha256=digest(args.catalog),
            observations_sha256=digest(args.observations),
            **(
                {"destination_sha256": digest(args.destination_catalog)}
                if args.destination_catalog
                else {}
            ),
            origin_boards=len(seen),
            contexts=len(contexts),
            node_cap=args.node_cap,
            counts=dict(counts),
            rows=rows,
        ),
    )
    print(len(contexts), dict(counts))


if __name__ == "__main__":
    main()
