"""Add key-replayed discovery routes to the merged public PC10 graph."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from chain_audit import (
    FULL,
    HEIGHT,
    PIECES,
    assert_live,
    landing,
    payable,
    score,
    seed_draws,
    shapes_and_kicks,
)
from retro_book import FORMAT, LOCKS
from retro_merge import MergedBook, board_key


def require(condition, message):
    if not condition:
        raise ValueError(message)


def route_graph(raw, route, bank, rules):
    """Replay the typed route and export its exact physical edges."""
    require(len(route["steps"]) == LOCKS, "Expected ten certified locks")
    draw = hold = mask = attack = 0
    combo = -1
    initial_bank = bank
    board = [0] * HEIGHT
    boards, edges = {"0": ()}, {}
    for step in route["steps"]:
        keys = step["keys"]
        used_hold, *move = step["move"]
        require(
            len(keys) == 15 and keys.count(10) == 1 and used_hold in (0, 1),
            "Invalid saved lock buffer",
        )
        end = keys.index(10)
        require(
            (keys[0] == 1) == used_hold
            and all(2 <= key <= 9 for key in keys[used_hold:end])
            and all(key == 11 for key in keys[end + 1 :]),
            "Invalid saved placement keys",
        )
        active = raw[draw]
        kind = active
        if used_hold:
            require(active != hold, "Redundant same-type hold in discovery")
            kind = hold or raw[draw + 1]
            draw += not hold
            hold = active
        draw += 1
        play = tuple(keys[used_hold : end + 1])
        descriptor, footprint = landing(board, kind, play, rules)
        require(list(descriptor) == move, "Saved descriptor disagrees with key replay")
        for row, col in footprint:
            board[row] |= 1 << col
        kept = [row for row in board if row != FULL]
        lines = HEIGHT - len(kept)
        board = [0] * lines + kept
        assert_live(board)
        after = board_key(board)
        pc = bool(lines and not after)
        previous = bank
        (bank, combo, earned), _, difficult = score(lines, move[-1], pc, bank, combo)
        require(
            board == step["after"]
            and [bank, combo, lines, earned, 0] == step["effects"]
            and bank == previous + bool(lines)
            and (not lines or difficult),
            "Saved board or score disagrees with key replay",
        )
        _, warm_base, _ = score(lines, move[-1], pc, 4, -1)
        dest = (mask << 1) | 1
        branches = [(dest, kind, False, lines, warm_base, play)]
        if len(play) < 15:
            branches.append((dest, kind, True, lines, warm_base, (1, *play)))
        edges[str(mask)] = branches
        boards[str(dest)] = after
        mask = dest
        attack += earned
    require(
        not any(board)
        and lines > 0
        and dict(draw=draw, hold=hold, bank=bank, combo=combo) == route["ending"]
        and attack == route["attack"]
        and attack + payable(bank) - payable(initial_bank) == route["credit"],
        "Saved route disagrees with final perfect-clear ledger",
    )
    return dict(boards=boards, edges=edges)


def expand(args):
    encoded = args.book.read_bytes()
    book = json.loads(encoded)
    require(book["format"] == FORMAT, "Expected a compiled PC10 book")
    base_stats = MergedBook(book).stats()
    captured = args.discovery.read_bytes()
    header, *rows = map(json.loads, captured.splitlines())
    config = header["settings"]
    require(
        config.get("retain_routes")
        and config["horizon"] == LOCKS
        and config["bank"] >= 4
        and config["target"] >= 12,
        "Expected a captured warm productive PC10 discovery archive",
    )
    seeds = {row["seed"] for row in rows}
    require(len(seeds) == len(rows), "Repeated discovery seed in capture")
    if args.held_out is not None:
        held_out = json.loads(args.held_out.read_bytes())
        require(
            held_out["book_sha256"] == sha256(encoded).hexdigest(),
            "Held-out survey used a different base graph",
        )
        require(
            seeds.isdisjoint(row["observation"]["seed"] for row in held_out["rows"]),
            "Captured routes overlap the held-out survey seeds",
        )
    graphs = {}
    counts = Counter()
    rules = shapes_and_kicks()
    for row in rows:
        raw = row["raw"]
        seed = row["seed"]
        require(
            seed_draws(seed, len(raw)) == raw,
            "Discovery draws disagree with the documented seed",
        )
        supply = tuple(map(PIECES.index, raw))
        routes = row["productive_routes"]
        require(
            len(routes) <= row["routes"].get("target", 0)
            and bool(routes) == bool(row["witness"]),
            "Capture counts disagree with the discovery summary",
        )
        counts["seeds"] += 1
        counts["qualifying_route_occurrences"] += len(routes)
        counts["seeds_with_multiple_routes"] += len(routes) > 1
        exit_count = len({tuple(sorted(route["ending"].items())) for route in routes})
        counts["same_exit_routes"] += len(routes) - exit_count
        for route in routes:
            require(route["credit"] >= config["target"], "Unproductive captured route")
            graph = route_graph(supply, route, config["bank"], rules)
            signature = (
                tuple(graph["boards"].values()),
                tuple(tuple(edges) for edges in graph["edges"].values()),
            )
            graphs.setdefault(signature, dict(seed=seed, native_capture=True, **graph))
    require(graphs, "No productive routes to merge")
    book["layouts"].extend(graphs.values())
    book["capture"] = dict(
        source_sha256=sha256(captured).hexdigest(),
        base_sha256=sha256(encoded).hexdigest(),
        discovery_seeds=sorted(seeds),
        distinct_placement_paths=len(graphs),
        **counts,
    )
    stats = MergedBook(book).stats()
    with args.output.open("x") as output:
        json.dump(book, output, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    print(
        json.dumps(dict(capture=book["capture"], baseline=base_stats, expanded=stats))
    )


def compare(args):
    baseline = json.loads(args.baseline.read_bytes())
    expanded = json.loads(args.expanded.read_bytes())
    require(
        (baseline["target"], baseline["fallback_rate"])
        == (expanded["target"], expanded["fallback_rate"]),
        "Bellman objectives differ",
    )
    past, current = baseline["rows"], expanded["rows"]
    require(
        [row["observation"] for row in past] == [row["observation"] for row in current],
        "Bellman observations differ",
    )
    comparable = [
        (before["native"], after["native"])
        for before, after in zip(past, current, strict=True)
        if before["native"]["stopped"] is None and after["native"]["stopped"] is None
    ]
    require(comparable, "No completed pairs of Bellman roots")
    for before, after in comparable:
        require(
            before["total_future_suffixes"] == after["total_future_suffixes"]
            and before["target_suffixes"] <= after["target_suffixes"],
            "Adding edges changed public worlds or reduced exact target coverage",
        )

    def summary(rows):
        full = [row["native"] for row in rows if row["native"]["stopped"] is None]
        bounded = [row["bounded"] for row in rows if row["bounded"]["stopped"] is None]

        def eligible(states):
            return sum(
                row["target_probability"] >= args.min_profit
                and row["expected_prefix_advantage"] >= 0
                for row in states
            )

        return dict(
            exact=len(full),
            bounded=len(bounded),
            exact_eligible=eligible(full),
            bounded_eligible=eligible(bounded),
        )

    paired_gain = [
        after["target_probability"] - before["target_probability"]
        for before, after in comparable
    ]
    print(
        json.dumps(
            dict(
                attempted=len(current),
                exact_pairs=len(comparable),
                higher_probability=sum(delta > 0 for delta in paired_gain),
                mean_probability_gain=mean(paired_gain),
                maximum_probability_gain=max(paired_gain),
                baseline=summary(past),
                expanded=summary(current),
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("expand")
    build.add_argument("book", type=Path)
    build.add_argument("discovery", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--held-out", type=Path)
    audit = commands.add_parser("compare")
    audit.add_argument("baseline", type=Path)
    audit.add_argument("expanded", type=Path)
    audit.add_argument("--min-profit", type=float, default=0.4)
    args = parser.parse_args()
    if args.command == "expand":
        expand(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
