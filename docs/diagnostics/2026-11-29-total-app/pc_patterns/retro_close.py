"""Close exact one-lock edges between existing adjacent-depth PC10 graph boards."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from gzip import compress, decompress
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from chain_audit import (
    PIECES,
    assert_live,
    landing,
    score,
    seed_draws,
    shapes_and_kicks,
)
from chain_frontier import offline
from known_book_oracle import materialize, search
from retro_bellman import Bellman, inventory_profiles, play
from retro_book import LOCKS, revealed
from retro_merge import MergedBook, checked_edge


FORMAT = "qtris-retro-pc10-edge-overlay-v1"
TYPES = np.arange(1, 8, dtype=np.int32)
WORDS = np.repeat(TYPES[:, None], 7, axis=1)
WORDS[:, 1] = TYPES % 7 + 1
WORDS[:, 2:] = [1, 2, 3, 4, 5]


def payload(path):
    encoded = path.read_bytes()
    return json.loads(encoded), sha256(encoded).hexdigest()


def layers(book, sample, seed):
    by_depth = [[] for _ in range(LOCKS + 1)]
    for source, (depth, _) in enumerate(book.nodes):
        by_depth[depth].append(source)
    rng = Random(seed)
    for depth, nodes in enumerate(by_depth[:-1]):
        sources = (
            nodes if not sample else sorted(rng.sample(nodes, min(sample, len(nodes))))
        )
        yield depth, sources, by_depth[depth + 1]


def scan(book, engine, sample, seed, chunk):
    boards = np.zeros((len(book.nodes), 40), dtype=np.uint16)
    for i, (_, rows) in enumerate(book.nodes):
        if rows:
            boards[i, -len(rows) :] = rows
    known = {branch: dict(edges) for branch, edges in book.edges.items()}
    before = Counter()
    for (source, _, _), group in known.items():
        before[source] += len(group)
    added, rows = [], []
    for depth, sources, targets in layers(book, sample, seed):
        destinations = {boards[i].tobytes(): i for i in targets}
        counts = Counter(existing_source_edges=sum(before[i] for i in sources))
        for begin in range(0, len(sources), chunk):
            slots = np.repeat(sources[begin : begin + chunk], 7)
            words = np.tile(WORDS, (len(slots) // 7, 1))
            result = engine.enumerate(
                boards[slots], words, [4] * len(slots), [-1] * len(slots)
            )
            root_indices = np.repeat(np.arange(len(slots)), np.diff(result.offsets))
            bank, _, cleared, attack, died = result.effects.T
            keep = np.flatnonzero((died == 0) & (bank == 4 + (cleared > 0)))
            counts["enumerated_actions"] += len(bank)
            counts["surviving_difficult_or_nonclear"] += len(keep)
            groups = {}
            for i in keep:
                target = destinations.get(result.boards[i].tobytes())
                if target is None:
                    continue
                root = root_indices[i]
                hold = bool(result.moves[i, 0])
                source, piece = int(slots[root]), int(words[root, int(hold)])
                edge = source, piece, hold, target, int(cleared[i]), int(attack[i])
                keys = tuple(int(key) for key in result.keys[i] if key != 11)
                previous = groups.get(edge)
                if previous is None or (len(keys), keys) < (len(previous), previous):
                    groups[edge] = keys
            new_sources = set()
            for edge, keys in sorted(groups.items()):
                source, _, hold, _, lines, _ = edge
                counts["exact_in_graph_effects"] += 1
                previous = known.get(edge[:3], {}).get(edge[3:])
                if previous is not None:
                    counts["already_in_book"] += 1
                    counts["shorter_keys_available"] += len(keys) < len(previous)
                    continue
                added.append((*edge, keys))
                new_sources.add(source)
                counts["added"] += 1
                counts["added_hold"] += hold
                counts["added_clears"] += bool(lines)
                counts["added_pc"] += bool(lines and not book.nodes[edge[3]][1])
            counts["sources_with_additions"] += len(new_sources)
        counts["existing_not_reproduced"] = (
            counts["existing_source_edges"] - counts["already_in_book"]
        )
        row = dict(depth=depth, sources=len(sources), targets=len(targets), **counts)
        print(row, flush=True)
        rows.append(row)
    return added, rows


def audit_edges(book, edges, seed, count):
    rng = Random(seed)
    rules = shapes_and_kicks()
    by_depth = {n: [] for n in range(LOCKS)}
    for edge in edges:
        by_depth[book.nodes[edge[0]][0]].append(edge)
    verified = 0
    for group in by_depth.values():
        for source, piece, hold, target, clears, base, keys in rng.sample(
            group, min(count, len(group))
        ):
            before, after = book.nodes[source][1], book.nodes[target][1]
            board = [0] * (40 - len(before)) + list(before)
            lock, cells = landing(board, piece, keys[int(hold) :], rules)
            for row, col in cells:
                board[row] |= 1 << col
            remaining = [row for row in board if row != 1023]
            lines = 40 - len(remaining)
            (bank, _, attack), _, difficult = score(
                lines, lock[-1], not any(remaining), 4, -1
            )
            post = [0] * lines + remaining
            assert_live(post)
            if post != [0] * (40 - len(after)) + list(after) or (
                lines,
                attack,
                bank,
                bool(difficult),
            ) != (clears, base, 4 + bool(clears), bool(clears)):
                raise RuntimeError("Closure edge differs in independent key replay")
            verified += 1
    return verified


def load_overlay(book, path, digest):
    """Add canonical new effects to a fresh matching MergedBook and return its overlay."""
    overlay = json.loads(decompress(path.read_bytes()))
    if (
        overlay["format"] != FORMAT
        or overlay["book_sha256"] != digest
        or overlay["sample_per_depth"]
    ):
        raise ValueError("Expected a full overlay for this exact graph")
    groups = {}
    for source, kind, hold, target, clears, base, keys in overlay["edges"]:
        if not 0 <= source < len(book.nodes) or not 0 <= target < len(book.nodes):
            raise ValueError("Overlay edge references an unknown node")
        _, hold, _, _, keys = checked_edge(
            (target, kind, hold, clears, base, keys),
            book.nodes[source],
            book.nodes[target],
        )
        branch = source, kind, hold
        if branch not in groups:
            groups[branch] = dict(book.edges.get(branch, ()))
        effect = target, clears, base
        if effect in groups[branch]:
            raise ValueError("Overlay repeats an existing edge")
        groups[branch][effect] = keys
    for branch, group in groups.items():
        book.edges[branch] = tuple(sorted(group.items()))
    book.choices.cache_clear()
    return overlay


def close(args):
    data, digest = payload(args.book)
    book = MergedBook(data)
    engine_type, _ = offline().native_modules()
    engine = engine_type(max_holes=50)
    began = perf_counter()
    edges, strata = scan(book, engine, args.sample, args.seed, args.chunk)
    checked = audit_edges(book, edges, args.seed, args.check)
    result = dict(
        format=FORMAT,
        book_sha256=digest,
        original=book.stats(),
        sample_per_depth=args.sample,
        sample_seed=args.seed,
        strata=strata,
        scalar_verified_edges=checked,
        seconds=perf_counter() - began,
        edges=edges,
    )
    with args.output.open("xb") as output:
        output.write(
            compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0)
        )
    print(
        f"{len(edges)} new effects, {checked} independently key-replayed, {result['seconds']:.2f}s",
        flush=True,
    )


def gauge(args):
    data, digest = payload(args.book)
    book = MergedBook(data)
    if args.seeds:
        previous, _ = payload(args.seeds)
        seeds = previous["sampled_seeds"][: args.count]
    else:
        seeds = range(args.seed, args.seed + args.count)
    banned = set(data.get("discovery_seeds", ())) | set(
        data.get("capture", {}).get("discovery_seeds", ())
    )
    if any(seed in banned for seed in seeds):
        raise ValueError("Cohort overlaps graph discovery")
    raw = {
        seed: tuple(map(PIECES.index, seed_draws(seed, args.locks + 12)))
        for seed in seeds
    }
    outcomes = {seed: {} for seed in raw}
    baseline_digest = None
    if args.baseline:
        previous, baseline_digest = payload(args.baseline)
        if (
            previous["book_sha256"] != digest
            or previous["settings"]["locks"] != args.locks
        ):
            raise ValueError("Baseline outcomes refer to a different graph or cap")
        results = {row["seed"]: row for row in previous["outcomes"]}
        if not raw.keys() <= results.keys():
            raise ValueError("Baseline does not cover the matched seed set")
        for seed in raw:
            outcomes[seed]["base"] = results[seed]
    rules = shapes_and_kicks()
    start = perf_counter()
    strongest, strongest_rank = None, (False, -1)
    accepted = []
    for arm in ("closed",) if args.baseline else ("base", "closed"):
        if arm == "closed":
            load_overlay(book, args.overlay, digest)
        profiles = inventory_profiles(book)
        print(arm, book.stats(), flush=True)
        for seed, stream in raw.items():
            row, routes = search(book, profiles, stream, args.locks)
            if routes and arm == "closed":
                segments, scoring, draw = materialize(stream, routes, rules)
                row["verified_independent_key_replay"] = True
                row["combo_uplift"] = scoring["combo_uplift"]
                before = outcomes[seed]["base"]
                rank = not before["target_at_cap"], row["total_credit"]
                best = (
                    args.witness
                    and row["total_credit"] > before["total_credit"]
                    and rank > strongest_rank
                )
                if args.paths or best:
                    witness = dict(
                        seed=seed,
                        baseline=before,
                        **row,
                        raw="".join(PIECES[p] for p in stream[: draw + 6]),
                        scoring=scoring,
                        segments=segments,
                        productive_app=scoring["productive_attack"] / args.locks,
                    )
                    if best:
                        strongest_rank, strongest = rank, witness
                    if args.paths:
                        accepted.append(witness)
            outcomes[seed][arm] = row
    for result in outcomes.values():
        base, closed = result["base"], result["closed"]
        if (closed["completed_locks"], closed["total_credit"]) < (
            base["completed_locks"],
            base["total_credit"],
        ):
            raise RuntimeError("Closure reduced the exact known-stream optimum")
    stats = {
        arm: dict(
            full=sum(row[arm]["reached_cap"] for row in outcomes.values()),
            target=sum(row[arm]["target_at_cap"] for row in outcomes.values()),
            credited=sum(row[arm]["total_credit"] for row in outcomes.values()),
        )
        for arm in ("base", "closed")
    }
    with args.output.open("x") as output:
        json.dump(
            dict(
                score_scope="Known true stream only, full exact graph dynamic program",
                created_at=datetime.now(timezone.utc).isoformat(),
                book_sha256=digest,
                baseline_sha256=baseline_digest,
                overlay_sha256=sha256(args.overlay.read_bytes()).hexdigest(),
                locks=args.locks,
                seconds=perf_counter() - start,
                stats=stats,
                outcomes=outcomes,
            ),
            output,
            indent=2,
        )
        output.write("\n")
    print(stats, flush=True)
    header = dict(
        book_sha256=digest,
        overlay_sha256=sha256(args.overlay.read_bytes()).hexdigest(),
        score_scope="Known true stream only",
        source_report=str(args.output),
    )
    if args.paths:
        with args.paths.open("x") as output:
            output.write(json.dumps(header) + "\n")
            for witness in accepted:
                output.write(json.dumps(witness, separators=(",", ":")) + "\n")
    if strongest is not None:
        with args.witness.open("x") as output:
            output.write(json.dumps(header) + "\n")
            output.write(json.dumps(strongest, separators=(",", ":")) + "\n")


def verify_public_reset(environment, seed, events):
    settings = dict(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=seed - 1,
        idx=0,
        use_shaping=False,
    )
    env = environment(**settings)
    state = env._reset()
    cols = 1 << np.arange(10, dtype=np.uint16)
    for event in events:
        expected = [event["active"], event["hold"], *event["preview"]]
        if state.observation["pieces"].tolist() != expected:
            raise RuntimeError(
                "Public game-core observation differs from the causal policy"
            )
        keys = event["keys"]
        padded = (*keys, *((11,) * (15 - len(keys))))
        state = env._step(np.asarray(padded, dtype=np.int64))
        effect = [
            env._scorer._b2b,
            env._scorer._combo,
            int(state.reward["clear"]),
            int(state.reward["attack"]),
            int(env._episode_ended),
        ]
        if (
            effect != event["effects"]
            or (env._board.astype(bool) @ cols).tolist() != event["board"]
        ):
            raise RuntimeError("Public game-core lock differs from the causal policy")


def public(args):
    data, digest = payload(args.book)
    book = MergedBook(data)
    seeds = tuple(range(args.seed, args.seed + args.count))
    banned = set(data.get("discovery_seeds", ())) | set(
        data.get("capture", {}).get("discovery_seeds", ())
    )
    if banned.intersection(seeds):
        raise ValueError("Public root comparison overlaps graph discovery")
    draws = {
        seed: tuple(map(PIECES.index, seed_draws(seed, 18 if args.follow else 6)))
        for seed in seeds
    }
    observations = {seed: raw[:6] for seed, raw in draws.items()}
    environment = None
    if args.follow:
        from known_book_keycheck import core

        environment = core()
    reports = {seed: dict(visible=visible) for seed, visible in observations.items()}
    for arm in ("base", "closed"):
        if arm == "closed":
            load_overlay(book, args.overlay, digest)
        planner = Bellman(book, capacity=args.nodes, profit_first=True)
        for seed, visible in observations.items():
            if args.follow:
                settings = SimpleNamespace(
                    target=args.target,
                    nodes=args.nodes,
                    seconds=args.seconds,
                    deadline=perf_counter() + (LOCKS + 1) * args.seconds,
                )
                result = play(planner, draws[seed], settings)
                verify_public_reset(environment, seed, result["events"])
                counts = result["decisions"][0]
                reports[seed][f"{arm}_real_follow"] = result
                print(
                    arm,
                    seed,
                    "follow",
                    result["locks"],
                    result["complete"],
                    result["credit"],
                    flush=True,
                )
            else:
                _, counts = planner.decide(
                    book.roots,
                    visible,
                    revealed(0, visible),
                    0,
                    -1,
                    -1,
                    args.target,
                    nodes=args.nodes,
                    seconds=args.seconds,
                )
            reports[seed][arm] = counts
            print(arm, seed, counts, flush=True)
    with args.output.open("x") as output:
        json.dump(
            dict(
                book_sha256=digest,
                overlay_sha256=sha256(args.overlay.read_bytes()).hexdigest(),
                settings=dict(
                    target=args.target,
                    max_nodes=args.nodes,
                    seconds=args.seconds,
                    follow=args.follow,
                ),
                scope="Exact public from-reset root over the compatible uniform seven-bag suffixes; target-first",
                roots=reports,
            ),
            output,
            indent=2,
        )
        output.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    build = commands.add_parser("close")
    build.add_argument("book", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument(
        "--sample", type=int, default=0, help="Optional sources per depth"
    )
    build.add_argument("--seed", type=int, default=77528)
    build.add_argument("--chunk", type=int, default=24)
    build.add_argument("--check", type=int, default=16)
    test = commands.add_parser("gauge")
    test.add_argument("book", type=Path)
    test.add_argument("overlay", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument(
        "--seeds", type=Path, help="Existing report containing sampled_seeds"
    )
    test.add_argument(
        "--baseline", type=Path, help="Reuse original exact oracle outcomes"
    )
    test.add_argument(
        "--witness", type=Path, help="Save strongest newly qualifying keys"
    )
    test.add_argument(
        "--paths", type=Path, help="Save every qualifying closed-graph path"
    )
    test.add_argument("--seed", type=int, default=361200)
    test.add_argument("--count", type=int, default=32)
    test.add_argument("--locks", type=int, default=10)
    causal = commands.add_parser("public")
    causal.add_argument("book", type=Path)
    causal.add_argument("overlay", type=Path)
    causal.add_argument("output", type=Path)
    causal.add_argument("--seed", type=int, default=361200)
    causal.add_argument("--count", type=int, default=4)
    causal.add_argument("--target", type=int, default=12)
    causal.add_argument("--nodes", type=int, default=750_000)
    causal.add_argument("--seconds", type=float, default=6.0)
    causal.add_argument(
        "--follow", action="store_true", help="Replay its actual cold decisions"
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output path")
    if args.command == "close":
        if args.chunk < 1 or min(args.sample, args.check) < 0:
            p.error("Invalid sample or batch limits")
        close(args)
    elif args.command == "gauge":
        if args.count < 1 or args.locks < LOCKS or args.locks % LOCKS:
            p.error("Choose positive limits and a multiple of ten locks")
        outputs = [path for path in (args.output, args.witness, args.paths) if path]
        if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
            p.error("Choose distinct fresh output paths")
        gauge(args)
    else:
        if min(args.count, args.nodes, args.seconds, args.target) <= 0:
            p.error("Expected positive public search limits and target")
        public(args)


if __name__ == "__main__":
    main()
