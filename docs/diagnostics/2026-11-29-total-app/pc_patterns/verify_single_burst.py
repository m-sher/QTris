"""Independently check four-single graph connectivity, keys and native rollout parity."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from chain_audit import landing, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import lock_keys
from retro_reentry import load_rollout
from single_burst_expand import FORMAT, code, decoded
from terminal_tsd_pc2 import pack, rows


def grounded(board):
    occupied = {
        (i, j)
        for i, line in enumerate(rows(board)[-4:])
        for j in range(10)
        if line & 1 << j
    }
    todo = deque(p for p in occupied if p[0] == 3)
    seen = set(todo)
    while todo:
        y, x = todo.popleft()
        for q in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if q in occupied and q not in seen:
                seen.add(q)
                todo.append(q)
    return seen == occupied


def rollout_parity(graph, rng):
    engine = load_rollout()
    stats = Counter()
    for depth in range(6):
        layer = graph[depth]
        source = np.unique(layer[:, 0]).tolist()
        dest = set(map(int, layer[:, 1]))
        selected = set(rng.sample(source, min(len(source), 96)))
        expected = defaultdict(dict)
        for b, a, p, _, _, keys in layer[np.isin(layer[:, 0], list(selected))].tolist():
            expected[b, p][a] = keys
        batch = [(m, p) for m in sorted(selected) for p in range(1, 8)]
        for start in range(0, len(batch), 96):
            chunk = batch[start : start + 96]
            out = engine.enumerate(
                [rows(b) for b, p in chunk],
                [(p, p, 1, 2, 3, 4, 5) for b, p in chunk],
                [4] * len(chunk),
                [-1] * len(chunk),
            )
            for i, mp in enumerate(chunk):
                got = {}
                for j in range(out.offsets[i], out.offsets[i + 1]):
                    if (
                        out.effects[j, 2]
                        or out.effects[j, 4]
                        or out.boards[j, :-4].any()
                    ):
                        continue
                    after = pack(out.boards[j])
                    if after in dest:
                        path = code(lock_keys(out.keys[j].tolist()))
                        got[after] = min(got.get(after, path), path)
                assert got == expected[mp]
                stats["native_pairs"] += 1
                stats["native_edges"] += len(got)
    return stats


def sample_core(graph, rng, rules):
    env = core()(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=0,
        idx=0,
        use_shaping=False,
        auto_fill_queue=False,
    )
    env._reset()
    queue = tuple(env._queue)
    kind = type(env._hold_piece)
    cols = 1 << np.arange(10)
    stats = Counter()
    for depth, layer in enumerate(graph):
        for j in rng.sample(range(len(layer)), min(48, len(layer))):
            before, after, p, n, base, path = map(int, layer[j])
            keys = decoded(path)
            assert keys[-1] == 10 and all(2 <= k <= 9 for k in keys[:-1])
            b = rows(before)
            pose, footprint = landing(b, p, keys, rules)
            for y, x in footprint:
                assert 36 <= y < 40 and not b[y] & 1 << x
                b[y] |= 1 << x
            kept = [r for r in b if r != 1023]
            assert len(kept) == 40 - n and [0] * n + kept == rows(after)
            if depth < 6:
                assert not n and not base and grounded(before) and grounded(after)
            else:
                assert n == 1 and (pose[-1] or not after)
                assert base == (6 if not after else 3 if pose[-1] == 2 else 1)
            stats["scalar_edges"] += 1
            for bank, combo in ((4, -1), (27, 3)):
                for swap in range(1 + (len(keys) < 15)):
                    other = p % 7 + 1
                    active, held = (other, p) if swap else (p, other)
                    env._active_piece = env._spawn_piece(kind(active))
                    env._hold_piece = kind(held)
                    env._board[:] = (np.asarray(rows(before))[:, None] & cols) != 0
                    env._vis_board[:] = env._board
                    env._queue = list(queue)
                    env._step_num = 0
                    env._scorer._b2b = bank
                    env._scorer._combo = combo
                    action = (1, *keys) if swap else keys
                    action = np.array(
                        [*action, *[11] * (15 - len(action))], dtype=np.int64
                    )
                    step = env._step(action)
                    assert ((env._board != 0) @ cols).tolist() == rows(after)
                    assert not env._episode_ended and int(step.reward["clear"]) == n
                    assert int(step.reward["attack"]) == base * (4 + max(combo, 0)) // 4
                    assert step.observation["b2b_combo_garbage"].tolist() == [
                        bank + bool(n),
                        combo + 1 if n else -1,
                        0,
                    ]
                    assert step.observation["pieces"].tolist() == [
                        queue[0].value,
                        active if swap else held,
                        *[x.value for x in queue[1:]],
                    ]
                    stats["core_held" if swap else "core_active"] += 1
    return stats


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("regions", "graph", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    region_bytes = args.regions.read_bytes()
    region = json.loads(gzip.decompress(region_bytes))
    with np.load(args.graph) as doc:
        meta = json.loads(doc["meta"].tobytes())
        graph = [doc[f"d{depth}"] for depth in range(10)]
    assert meta["format"] == FORMAT and meta["atlas_sha256"] == region["atlas_sha256"]
    assert meta["regions_sha256"] == sha256(region_bytes).hexdigest()
    assert region["legal_targets"] == 28922
    reachable = np.array([0], np.uint64)
    for depth, layer in enumerate(graph):
        assert layer.shape == (meta["layers"][depth]["useful_edges"], 6)
        assert len(np.unique(layer[:, :5], axis=0)) == len(layer)
        assert np.array_equal(np.unique(layer[:, 0]), reachable)
        assert int(layer[:, :2].max()) < 1 << 40
        assert ((layer[:, 2] >= 1) & (layer[:, 2] <= 7)).all()
        assert np.all(layer[:, 3] == (depth >= 6))
        reachable = np.unique(layer[:, 1])
        if depth < 6:
            assert np.isin(reachable, region["sorted_layers"][depth + 1]).all()
        if depth == 5:
            assert len(reachable) == meta["physical_targets"]
    assert reachable.tolist() == [0]
    rng = Random(921)
    native = rollout_parity(graph, rng)
    samples = sample_core(graph, rng, shapes_and_kicks())
    result = dict(
        graph_sha256=sha256(args.graph.read_bytes()).hexdigest(),
        meta=meta,
        keyed_edges=sum(map(len, graph)),
        parity=dict(native),
        scalar_and_core=dict(samples),
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
