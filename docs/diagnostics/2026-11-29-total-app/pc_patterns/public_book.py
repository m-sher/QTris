"""Measure supply coverage of native, reorderable construction templates."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from functools import cache
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from chain_frontier import offline


NAMES = "?IJLOSTZ"


def board(rows):
    out = np.zeros(40, np.uint16)
    if len(rows):
        out[-len(rows) :] = rows[::-1]
    return out


def cells(tile):
    out = np.zeros(40, np.uint16)
    for x, y in tile["cells"]:
        out[39 - y] |= 1 << x
    return out


def build(spec, engine):
    start = board(spec["start"]["rows"])
    graph = defaultdict(list)
    lengths = []
    for stage, data in enumerate(spec["stages"]):
        tiles = data["tiles"]
        n = len(tiles)
        total = (1 << n) - 1
        lengths.append(n)
        target = board(data["targets"][0]["rows"])
        parts = [cells(t) for t in tiles]
        required = data["required_clears"]
        if n != data["locks"] or len(required) > 1 or len(data["targets"]) != 1:
            raise ValueError(
                "Expected one exact target and at most one final clear per stage"
            )
        for used in range(total):
            here = start.copy()
            for i, part in enumerate(parts):
                if used & (1 << i):
                    here |= part
            if np.any(here == 1023):
                continue
            for j, tile in enumerate(tiles):
                new = used | (1 << j)
                if used == new or (here & parts[j]).any():
                    continue
                placed = here | parts[j]
                full = placed == 1023
                lines = int(full.sum())
                if lines != (required[0]["lines"] if new == total and required else 0):
                    continue
                expected = np.r_[np.zeros(lines, np.uint16), placed[~full]]
                if new == total and not np.array_equal(expected, target):
                    continue
                piece = NAMES.index(tile["piece"])
                dummy = piece % 7 + 1
                obs = [[piece, dummy, 1, 2, 3, 4, 5], [dummy, piece, 1, 2, 3, 4, 5]]
                batch = engine.enumerate(np.stack((here, here)), obs, [4, 4], [-1, -1])
                for holding in (0, 1):
                    lo, hi = batch.offsets[holding : holding + 2]
                    moves = batch.moves[lo:hi]
                    effects = batch.effects[lo:hi]
                    match = (
                        (batch.boards[lo:hi] == expected).all(axis=1)
                        & (moves[:, 0] == holding)
                        & (effects[:, 2] == lines)
                        & (effects[:, 4] == 0)
                        & (effects[:, 0] >= 4)
                    )
                    if (
                        required
                        and new == total
                        and required[0].get("spin") == "full_t"
                    ):
                        match &= moves[:, 4] == 2
                    if (
                        required
                        and new == total
                        and required[0].get("perfect")
                        and expected.any()
                    ):
                        raise ValueError("Template specifies an occupied perfect clear")
                    indices = np.flatnonzero(match) + lo
                    if len(indices):
                        best = min(
                            indices,
                            key=lambda i: (
                                np.count_nonzero(batch.keys[i] != 11),
                                tuple(batch.keys[i]),
                            ),
                        )
                        dest = (stage + 1, 0) if new == total else (stage, new)
                        graph[(stage, used)].append(
                            (piece, holding, dest, tuple(map(int, batch.keys[best])))
                        )
        start = target
    return graph, lengths


def mirrored(spec):
    result = deepcopy(spec)
    swap = str.maketrans("JLSZ", "LJZS")

    def flip(rows):
        return [int(f"{row:010b}"[::-1], 2) for row in rows]

    result["start"]["rows"] = flip(result["start"]["rows"])
    for stage in result["stages"]:
        for target in stage["targets"]:
            target["rows"] = flip(target["rows"])
        for tile in stage["tiles"]:
            tile["piece"] = tile["piece"].translate(swap)
            tile["cells"] = [[9 - x, y] for x, y in tile["cells"]]
    return result


def variants(spec, engine, mirror):
    combined = defaultdict(list)
    for variant, layout in enumerate([spec, mirrored(spec)] if mirror else [spec]):
        graph, lengths = build(layout, engine)
        for node, edges in graph.items():
            parent = (0, 0) if node == (0, 0) else (variant, *node)
            combined[parent].extend(
                (piece, held, (variant, *dest), keys)
                for piece, held, dest, keys in edges
            )
    return combined, lengths


def options(graph, node, pieces, hold, draw):
    active = pieces[draw]
    for piece, holding, dest, keys in graph.get(node, ()):
        candidate = (hold or pieces[draw + 1]) if holding else active
        if candidate != piece or (holding and hold == active):
            continue
        yield (
            dest,
            (active if holding else hold),
            draw + 1 + int(holding and not hold),
            keys,
        )


def evaluator(graph, stream):
    @cache
    def depth(node, hold, draw):
        return max(
            (
                1 + depth(dest, h, i)
                for dest, h, i, _ in options(graph, node, stream, hold, draw)
            ),
            default=0,
        )

    return depth


def remaining(prefix):
    """Infer the unseen remainder from exposed draws since the known bag boundary."""
    phase = len(prefix) % 7
    seen = set(prefix[-phase:]) if phase else set()
    if len(seen) != phase:
        raise ValueError("Exposed bag violates seven-bag supply")
    return sorted(set(range(1, 8)) - seen)


def hypothetical(prefix, count, rng):
    draws = list(prefix)
    bag = remaining(prefix)
    rng.shuffle(bag)
    draws.extend(bag)
    while len(draws) < count:
        fresh = list(range(1, 8))
        rng.shuffle(fresh)
        draws.extend(fresh)
    return tuple(draws)


def play(graph, stream, hold, draw, horizon, samples, seed):
    node = (0, 0)
    trace = []
    while len(trace) < horizon:
        visible = stream[: draw + 6]
        actions = list(options(graph, node, visible, hold, draw))
        if not actions:
            break
        if len(actions) > 1:
            # The seed for ranking depends only on public observations and solver configuration.
            rng = Random(f"{seed}:{node}:{hold}:{visible}")
            scores = np.zeros(len(actions))
            for _ in range(samples):
                pretend = hypothetical(visible, horizon + draw + 9, rng)
                depth = evaluator(graph, pretend)
                for k, (dest, h, i, _) in enumerate(actions):
                    scores[k] += depth(dest, h, i)
            chosen = actions[int(np.argmax(scores))]
        else:
            chosen = actions[0]
        node, hold, draw, keys = chosen
        trace.append(dict(node=node, hold=hold, draw=draw, keys=keys))
    return trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=61500)
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--public-games", type=int, default=256)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--random-seeds", action="store_true")
    a = p.parse_args()
    if a.games < 1 or not 0 <= a.public_games <= a.games or a.samples < 1:
        p.error("Invalid game or sample count")
    engine, rng = offline().native_modules()
    spec = json.loads(a.template.read_text())
    start = perf_counter()
    graph, lengths = variants(spec, engine(), a.mirror)
    horizon = sum(lengths)
    base = spec["start"]
    hold, draw = base["hold"], base["raw_offset"]
    hist, public = Counter(), Counter()
    witnesses, public_witnesses = [], []
    seed_list = (
        np.random.default_rng(a.seed).choice(2**31 - 2, size=a.games, replace=False) + 1
        if a.random_seeds
        else range(a.seed, a.seed + a.games)
    )
    supported = Counter()
    for k, seed in enumerate(seed_list):
        seed = int(seed)
        stream = tuple(map(int, offline().piece_stream(rng, seed, horizon + draw + 9)))
        value = evaluator(graph, stream)((0, 0), hold, draw)
        hist[value] += 1
        if value == horizon and len(witnesses) < 12:
            witnesses.append(seed)
        if k < a.public_games or value == horizon:
            trace = play(graph, stream, hold, draw, horizon, a.samples, 4317)
            if len(trace) > value:
                raise AssertionError(
                    "Public trajectory exceeds offline membership depth"
                )
            if k < a.public_games:
                public[len(trace)] += 1
            if value == horizon:
                supported[len(trace)] += 1
            if len(trace) == horizon and len(public_witnesses) < 4:
                public_witnesses.append(
                    dict(
                        seed=seed,
                        hold_count=sum(1 in event["keys"] for event in trace),
                        trace=trace,
                    )
                )
    out = dict(
        template=str(a.template),
        start=base,
        locks=horizon,
        seed=a.seed,
        games=a.games,
        public_games=a.public_games,
        samples=a.samples,
        stage_lengths=lengths,
        elapsed=perf_counter() - start,
        exact_tile_offline_depths=hist,
        public_depths=public,
        public_depths_on_all_offline_compatible=supported,
        use_mirror=a.mirror,
        random_seeds=a.random_seeds,
        offline_example_seeds=witnesses,
        public_witnesses=public_witnesses,
    )
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "public_witnesses"}, flush=True)


if __name__ == "__main__":
    main()
