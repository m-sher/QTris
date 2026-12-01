"""Test exact two-lock bridges through one outside-book PC10 board."""

import argparse
from collections import Counter, defaultdict
from gzip import compress, decompress
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from known_book_keycheck import core
from retro_book import LOCKS, payable, revealed, score_lock
from retro_close import WORDS, audit_edges, load_overlay, payload
from retro_cold import NativePublic
from retro_merge import MergedBook, board_key, checked_edge
from retro_reentry import load_rollout
from retro_warm import PackedBook, load_library


FORMAT = "qtris-retro-pc10-bridge-overlay-v1"
COLS = 1 << np.arange(10, dtype=np.uint16)


def full_board(rows):
    return (0,) * (40 - len(rows)) + tuple(rows)


def board_bytes(rows):
    return np.asarray(full_board(rows), dtype=np.uint16).tobytes()


def enumerate_edges(engine, boards, sources, eligible, height, chunk, counts):
    """Enumerate typed warm keep effects and retain destinations selected by the caller."""
    for start in range(0, len(sources), chunk):
        subset = sources[start : start + chunk]
        ids = np.repeat(subset, 7)
        supply = np.tile(WORDS, (len(subset), 1))
        batch = engine.enumerate(boards[ids], supply, [4] * len(ids), [-1] * len(ids))
        owners = np.repeat(np.arange(len(ids)), np.diff(batch.offsets))
        bank, _, rows, attack, death = batch.effects.T
        keep = (death == 0) & (bank == 4 + (rows != 0))
        if height < 40:
            keep &= ~batch.boards[:, : 40 - height].any(axis=1)
        counts["enumerated_actions"] += len(bank)
        counts["alive_keep_within_height"] += int(keep.sum())
        for index in np.flatnonzero(keep):
            destination = batch.boards[index].tobytes()
            if not eligible(destination):
                continue
            owner = owners[index]
            swap = bool(batch.moves[index, 0])
            edge = (
                int(ids[owner]),
                int(supply[owner, int(swap)]),
                swap,
                int(rows[index]),
                int(attack[index]),
            )
            yield destination, edge, tuple(int(k) for k in batch.keys[index] if k != 11)


def store(mapping, destination, edge, keys):
    effects = mapping[destination]
    prior = effects.get(edge)
    if prior is None or (len(keys), keys) < (len(prior), prior):
        effects[edge] = keys


def scan(book, sources, args):
    engine = load_rollout()
    by_depth = defaultdict(list)
    known = defaultdict(dict)
    for node, (depth, rows) in enumerate(book.nodes):
        known[depth][board_bytes(rows)] = node
    for node in sources:
        by_depth[book.nodes[node][0]].append(node)
    boards = np.asarray([full_board(key) for _, key in book.nodes], dtype=np.uint16)
    bridges, reports = [], []
    start = perf_counter()
    for depth, group in sorted(by_depth.items()):
        began = perf_counter()
        incoming, outgoing = defaultdict(dict), defaultdict(dict)
        a, b = Counter(), Counter()
        current = known[depth + 1]
        for destination, edge, keys in enumerate_edges(
            engine,
            boards,
            group,
            lambda item: item not in current,
            args.height,
            args.chunk,
            a,
        ):
            store(incoming, destination, edge, keys)
        candidates = sorted(incoming)
        following = known[depth + 2]
        if candidates:
            middle = np.frombuffer(b"".join(candidates), dtype=np.uint16).reshape(
                -1, 40
            )
            for destination, (index, kind, swap, rows, attack), keys in enumerate_edges(
                engine,
                middle,
                list(range(len(middle))),
                following.__contains__,
                40,
                args.chunk,
                b,
            ):
                store(
                    outgoing,
                    candidates[index],
                    (following[destination], kind, swap, rows, attack),
                    keys,
                )
        reports.append(
            dict(
                depth=depth,
                sources=len(group),
                proposed_midpoints=len(candidates),
                kept_midpoints=len(outgoing),
                first_scan=a,
                second_scan=b,
                seconds=perf_counter() - began,
            )
        )
        for midpoint, exits in sorted(outgoing.items()):
            bridges.append(
                dict(
                    depth=depth + 1,
                    board=board_key(
                        tuple(map(int, np.frombuffer(midpoint, dtype=np.uint16)))
                    ),
                    incoming=[
                        (*effect, keys)
                        for effect, keys in sorted(incoming[midpoint].items())
                    ],
                    outgoing=[
                        (*effect, keys) for effect, keys in sorted(exits.items())
                    ],
                )
            )
        print("bridge scan", reports[-1], flush=True)
    return bridges, reports, perf_counter() - start


def apply_bridges(book, bridges):
    """Merge certified new nodes while preserving all previous physical effects."""
    old = book.nodes
    nodes = {(row["depth"], board_key(tuple(row["board"]))) for row in bridges}
    if len(nodes) != len(bridges) or nodes.intersection(old):
        raise ValueError(
            "Expected distinct intermediate boards outside existing layers"
        )
    book.nodes = tuple(sorted(nodes.union(old)))
    index = {node: number for number, node in enumerate(book.nodes)}
    remap = {previous: index[node] for previous, node in enumerate(old)}
    branches = {
        (remap[previous], kind, swap): dict(
            ((remap[dest], rows, base), keys) for (dest, rows, base), keys in edges
        )
        for (previous, kind, swap), edges in book.edges.items()
    }
    additions = []
    for bridge in bridges:
        mid = index[bridge["depth"], tuple(bridge["board"])]
        if not bridge["incoming"] or not bridge["outgoing"]:
            raise ValueError("Bridge lacks an existing entrance or exit")
        legs = [
            (remap[node], kind, swap, mid, rows, base, keys)
            for node, kind, swap, rows, base, keys in bridge["incoming"]
        ] + [
            (mid, kind, swap, remap[node], rows, base, keys)
            for node, kind, swap, rows, base, keys in bridge["outgoing"]
        ]
        for source, kind, swap, dest, rows, base, keys in legs:
            kind, swap, rows, base, keys = checked_edge(
                (dest, kind, swap, rows, base, keys),
                book.nodes[source],
                book.nodes[dest],
            )
            group = branches.setdefault((source, kind, swap), {})
            if (dest, rows, base) in group:
                raise ValueError("Bridge repeats a physical edge")
            group[dest, rows, base] = keys
            additions.append((source, kind, swap, dest, rows, base, keys))
    book.edges = {
        branch: tuple(sorted(group.items())) for branch, group in branches.items()
    }
    book.roots = tuple(remap[root] for root in book.roots)
    book.choices.cache_clear()
    book._scenario_cache.clear()
    return additions


def load_bridge_overlay(book, path, book_digest, closure_digest):
    archive = json.loads(decompress(path.read_bytes()))
    if (archive["format"], archive["base_sha256"], archive["closure_sha256"]) != (
        FORMAT,
        book_digest,
        closure_digest,
    ):
        raise ValueError("Bridge overlay does not match the closed book")
    return apply_bridges(book, archive["bridges"])


def play(environment, library, packed, seed, args, *, budget_ms, novel):
    """Follow the exact book through consecutive empty exits in the real game core."""
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=seed - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()
    steps, cycles = [], []
    after_hold_draws = 6
    mask = gross = origin_credit = 0
    states = packed.book.roots
    failure = None
    with NativePublic(library, packed, args.cache_bits) as planner:
        for _ in range(args.cycles * LOCKS):
            began = perf_counter()
            obs = state.observation
            active, hold, *preview = map(int, obs["pieces"])
            bank, combo, pending = map(int, obs["b2b_combo_garbage"])
            visible = (active, *preview)
            mask = revealed(mask, visible[-after_hold_draws:])
            depth, board = packed.book.nodes[states[0]]
            physical = (np.asarray(obs["board"])[..., 0] != 0) @ COLS
            if pending or tuple(physical) != full_board(board)[-len(physical) :]:
                raise RuntimeError("Public board disagrees with the backed graph node")
            if depth == 0:
                target = args.warm_target if bank >= 4 else 0
                origin_credit = gross + payable(bank)
            goal = target - (gross + payable(bank) - origin_credit)
            action, report = planner.decide(
                states,
                visible,
                mask,
                hold,
                bank,
                combo,
                goal,
                deadline=began + budget_ms / 1000,
                nodes=args.nodes,
            )
            event = dict(
                depth=depth,
                board=board,
                visible=visible,
                hold=hold,
                mask=mask,
                bank=bank,
                combo=combo,
                goal=goal,
                query=report,
            )
            if action is None:
                failure = dict(
                    event, reason=report["stopped"] or "no_book_continuation"
                )
                break
            keys = np.full(15, 11, dtype=np.int64)
            keys[: len(action.keys)] = action.keys
            latency = 1000 * (perf_counter() - began)
            if latency > budget_ms:
                failure = dict(event, reason="serialization_deadline")
                break
            state = env._step(keys)
            after_bank, after_combo, attack = score_lock(
                bank, combo, action.lines, action.base
            )
            after = state.observation
            result = (
                int(after["b2b_combo_garbage"][0]),
                int(after["b2b_combo_garbage"][1]),
                int(state.reward["clear"]),
                int(state.reward["attack"]),
                bool(env._episode_ended),
            )
            if (
                result != (after_bank, after_combo, action.lines, attack, False)
                or after_bank < bank
                or int(after["pieces"][1]) != action.held
                or tuple((env._board != 0) @ COLS) != full_board(action.board)
            ):
                raise RuntimeError(
                    "Physical keys disagree with the predicted graph edge"
                )
            gross += attack
            after_hold_draws = action.consumed
            steps.append(
                dict(
                    event,
                    keys=action.keys,
                    effects=result,
                    after=action.board,
                    after_hold=action.held,
                    bridge=(depth + 1, action.board) in novel,
                    keys_ready_ms=latency,
                )
            )
            states = action.states
            if packed.book.done(states):
                cycles.append(
                    dict(
                        credit=gross + payable(after_bank) - origin_credit,
                        generated=gross,
                        payable=payable(after_bank),
                        bank=after_bank,
                        hold=action.held,
                        target=target,
                    )
                )
                states = packed.book.roots
    return dict(seed=seed, cycles=cycles, steps=steps, failure=failure)


def select_sources(book, dev, maximum):
    counts = Counter()
    lookup = {key: index for index, key in enumerate(book.nodes)}
    for game in dev:
        stop = game["failure"]
        if stop is None or stop["reason"] != "no_book_continuation":
            continue
        for weight, event in ((3, stop), *((1, row) for row in game["steps"][-2:])):
            depth = event["depth"]
            if 1 <= depth <= LOCKS - 2:
                counts[lookup[depth, tuple(event["board"])]] += weight
    return counts.most_common(maximum)


def typed_splices(book, states, visible, hold, novel):
    depth = book.nodes[states[0]][0]
    mid = []
    exits = set()
    for first in book.choices(states, *visible[:2], hold):
        if (depth + 1, first.board) not in novel:
            continue
        second = book.choices(
            first.states, *visible[first.consumed : first.consumed + 2], first.held
        )
        mid.append(len(second))
        exits.update(choice.states[0] for choice in second)
    return dict(
        typed_first_legs=len(mid), typed_splice_paths=sum(mid), rejoin_nodes=len(exits)
    )


def replay_stops(library, packed, dev, args, novel=()):
    lookup = {key: index for index, key in enumerate(packed.book.nodes)}
    answers = []
    with NativePublic(library, packed, args.cache_bits) as planner:
        for game in dev:
            stop = game["failure"]
            if stop is None or stop["reason"] != "no_book_continuation":
                continue
            states = (lookup[stop["depth"], tuple(stop["board"])],)
            action, evidence = planner.decide(
                states,
                stop["visible"],
                stop["mask"],
                stop["hold"],
                stop["bank"],
                stop["combo"],
                stop["goal"],
                deadline=perf_counter() + args.exact_ms / 1000,
                nodes=args.nodes,
            )
            answers.append(
                dict(
                    seed=game["seed"],
                    depth=stop["depth"],
                    recovered=action is not None,
                    evidence=evidence,
                    **typed_splices(
                        packed.book, states, stop["visible"], stop["hold"], novel
                    ),
                )
            )
    return answers


def summarize(games):
    roots = [g["steps"][0] if g["steps"] else g["failure"] for g in games]
    solved = [r["query"] for r in roots if r["query"]["stopped"] is None]
    return dict(
        games=len(games),
        first_pc=sum(bool(g["cycles"]) for g in games),
        two_pc=sum(len(g["cycles"]) >= 2 for g in games),
        total_cycles=sum(len(g["cycles"]) for g in games),
        bridge_midpoints_played=sum(s["bridge"] for g in games for s in g["steps"]),
        actual_keys=sum(len(g["steps"]) for g in games),
        stops=Counter(g["failure"]["reason"] for g in games if g["failure"]),
        exact_root_requests=len(solved),
        root_completed_suffixes=sum(v["completed_suffixes"] for v in solved),
        root_compatible_suffixes=sum(v["total_future_suffixes"] for v in solved),
        root_query_ms=[v["milliseconds"] for v in solved],
        max_key_ready_ms=max(
            (s["keys_ready_ms"] for g in games for s in g["steps"]), default=0
        ),
    )


def cohort(environment, library, packed, seeds, args, budget, novel=()):
    return [
        play(environment, library, packed, seed, args, budget_ms=budget, novel=novel)
        for seed in seeds
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("book", "closure", "library", "overlay", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--dev-seed", type=int, default=361200)
    parser.add_argument("--dev-games", type=int, default=16)
    parser.add_argument("--seed", type=int, default=361540)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--sources", type=int, default=36)
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=40)
    parser.add_argument("--check", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--warm-target", type=int, default=12)
    parser.add_argument("--ms", type=float, default=90)
    parser.add_argument("--exact-ms", type=float, default=500)
    parser.add_argument("--nodes", type=int, default=1_500_000)
    parser.add_argument("--cache-bits", type=int, default=20)
    args = parser.parse_args()
    training = range(args.dev_seed, args.dev_seed + args.dev_games)
    held_out = range(args.seed, args.seed + args.games)
    if (
        args.output.exists()
        or args.overlay.exists()
        or args.output == args.overlay
        or not 0 < args.ms <= 100
        or not args.exact_ms >= args.ms
        or not 1 <= args.height <= 40
        or not 0 <= args.warm_target <= 63
        or not 4 <= args.cache_bits <= 23
        or min(
            args.games,
            args.dev_games,
            args.chunk,
            args.sources,
            args.cycles,
            args.nodes,
        )
        < 1
    ):
        parser.error("Expected fresh output and overlay paths and a live budget")
    data, digest = payload(args.book)
    discovery = set(data["discovery_seeds"]) | set(data["capture"]["discovery_seeds"])
    if (set(training) | set(held_out)) & discovery or set(training) & set(held_out):
        parser.error(
            "Discovery, bridge development and prospective test seeds must be disjoint"
        )
    closure_digest = sha256(args.closure.read_bytes()).hexdigest()
    book = MergedBook(data)
    load_overlay(book, args.closure, digest)
    library = load_library(args.library)
    environment = core()
    base = PackedBook(book)
    dev = cohort(environment, library, base, training, args, args.exact_ms)
    sources = select_sources(book, dev, args.sources)
    print("development", summarize(dev), "selected sources", len(sources), flush=True)
    bridges, scans, seconds = scan(book, [node for node, _ in sources], args)
    original_counts = (len(book.nodes), sum(map(len, book.edges.values())))
    original = cohort(environment, library, base, held_out, args, args.exact_ms)
    original_timed = cohort(environment, library, base, held_out, args, args.ms)
    print(
        "closed", summarize(original), "bounded", summarize(original_timed), flush=True
    )
    additions = apply_bridges(book, bridges)
    verified = audit_edges(book, additions, args.dev_seed, args.check)
    encoded = compress(
        json.dumps(
            dict(
                format=FORMAT,
                base_sha256=digest,
                closure_sha256=closure_digest,
                bridges=bridges,
                sampled_independent_key_replays=verified,
            ),
            separators=(",", ":"),
        ).encode(),
        mtime=0,
    )
    with args.overlay.open("xb") as output:
        output.write(encoded)
    novel = {(b["depth"], tuple(b["board"])) for b in bridges}
    augmented = PackedBook(book)
    rescued = replay_stops(library, augmented, dev, args, novel)
    alternative = cohort(
        environment, library, augmented, held_out, args, args.exact_ms, novel
    )
    alternative_timed = cohort(
        environment, library, augmented, held_out, args, args.ms, novel
    )
    report = dict(
        methods=__doc__,
        base_sha256=digest,
        closure_sha256=closure_digest,
        overlay_sha256=sha256(encoded).hexdigest(),
        overlay_bytes=len(encoded),
        original_counts=dict(nodes=original_counts[0], edges=original_counts[1]),
        added_nodes=len(bridges),
        added_edges=len(additions),
        scalar_key_checks=verified,
        scan_seconds=seconds,
        scans=scans,
        development=dev,
        selected_sources=sources,
        dev_failure_recheck=rescued,
        held_out={
            arm: dict(summary=summarize(games), episodes=games)
            for arm, games in (
                ("closed_exact", original),
                ("closed_bounded", original_timed),
                ("bridge_exact", alternative),
                ("bridge_bounded", alternative_timed),
            )
        },
        settings={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    )
    if "tensorflow" in sys.modules:
        raise RuntimeError("Bridge experiments unexpectedly imported TensorFlow")
    with args.output.open("x") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")
    print(
        "bridge summary",
        {k: v["summary"] for k, v in report["held_out"].items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
