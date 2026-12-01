"""Verify wildcard depth-four catalogues and their registered development origins."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from chain_audit import landing, shapes_and_kicks
from terminal_tsd_pc2 import pack, rows
from tsd_discovery_overlay import reflect
from visible_survival_audit import core, real_replay


def registered(catalog, directory, rules, env):
    observations = Counter()
    seeds = set()
    core_keys = 0
    for name, digest in catalog["sources"].items():
        raw = (directory / name).read_bytes()
        assert sha256(raw).hexdigest() == digest
        for g in json.loads(raw)["episodes"]:
            assert g["seed"] not in seeds
            seeds.add(g["seed"])
            t = g["trajectory"]
            checked = False
            for i, lock in enumerate(t):
                if (
                    not i
                    or i + 10 > len(t)
                    or not lock["pieces_before"][1]
                    or any(t[i - 1]["board"])
                    or t[i - 1]["effect"][0] < 4
                ):
                    continue
                path = t[i : i + 4]
                b = path[-1]["board"]
                if (
                    any(b[:-4])
                    or sum(mask.bit_count() for mask in b) != 16
                    or any(a["effect"][2] or a["effect"][4] for a in path)
                ):
                    continue
                m = pack(b)
                observations[min(m, reflect(m))] += 1
                if not checked:
                    result = real_replay(g, i, [v["keys"] for v in path], rules, env)
                    assert result[-1]["board"] == b
                    assert result[-1]["hold"] == path[-1]["pieces_after"][1]
                    assert all(
                        row["effect"] == e["effect"]
                        for row, e in zip(result, path, strict=True)
                    )
                    core_keys += i + 4
                    checked = True
    assert seeds == set(catalog["seeds"])
    discovery = catalog["discovery"]
    assert sum(observations.values()) == discovery["eligible"]
    assert len(observations) == discovery["distinct"]
    ranked = sorted(observations, key=lambda x: (-observations[x], x))
    assert [
        [m, observations[m]] for m in ranked[: len(discovery["ranked"])]
    ] == discovery["ranked"]
    assert {m for key, _ in discovery["ranked"] for m in (key, reflect(key))} == set(
        discovery["anchors"]
    )
    return core_keys


def verify_records(catalog, rules):
    sample = defaultdict(list)
    layers = defaultdict(list)
    counts = Counter()
    for key in ("prefix_records", "suffix_records"):
        seen = set()
        for d, before, after, p, lines, base, keys in catalog[key]:
            assert (d < 4) == (key == "prefix_records")
            assert before.bit_length() <= 40 and after.bit_length() <= 40
            assert (d == 9) == (after == 0)
            assert 0 < len(keys) <= 15 and keys[-1] == 10
            assert all(2 <= k <= 9 for k in keys[:-1])
            b = rows(before)
            pose, footprint = landing(b, p, keys, rules)
            for y, x in footprint:
                assert 36 <= y < 40 and not b[y] & (1 << x)
                b[y] |= 1 << x
            kept = [bits for bits in b if bits != 1023]
            assert len(kept) == 40 - lines and [0] * lines + kept == rows(after)
            if lines:
                assert pose[-1] or not after
                expected = (0, 2, 4, 6, 0) if pose[-1] == 2 else (0, 0, 1, 2, 4)
                expected_base = expected[lines] + 1 if after else 6
            else:
                expected_base = 0
            assert base == expected_base
            effect = d, before, after, p, lines, base
            assert effect not in seen
            seen.add(effect)
            layers[d].append((before, after))
            sample[d, lines, base].append((*effect, keys))
            counts["hold_compatible"] += len(keys) < 15
            counts[key] += 1
    anchor = set(catalog["discovery"]["anchors"])
    reachable = {0}
    for d in range(10):
        assert all(b in reachable for b, _ in layers[d])
        reachable = {a for _, a in layers[d]}
        if d == 3:
            assert reachable == anchor
    assert reachable == {0}
    viable = {0}
    for d in range(9, 3, -1):
        assert all(a in viable for _, a in layers[d])
        viable = {b for b, _ in layers[d]}
    counts["anchors_with_suffix"] = len(viable)
    return counts, sample


def sample_core(samples, env_class, n):
    env = env_class(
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
    count = Counter()
    rng = Random(9321)
    for options in samples.values():
        for _, before, after, p, lines, base, keys in rng.sample(
            options, min(n, len(options))
        ):
            for bank, combo in ((4, -1), (11, 0), (37, 3)):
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
                    path = ([1] if swap else []) + keys
                    path += [11] * (15 - len(path))
                    step = env._step(np.asarray(path, dtype=np.int64))
                    assert not env._episode_ended and int(step.reward["clear"]) == lines
                    assert int(step.reward["attack"]) == base * (4 + max(combo, 0)) // 4
                    assert ((env._board != 0) @ cols).tolist() == rows(after)
                    assert step.observation["b2b_combo_garbage"].tolist() == [
                        bank + int(bool(lines)),
                        combo + 1 if lines else -1,
                        0,
                    ]
                    assert step.observation["pieces"].tolist() == [
                        queue[0].value,
                        active if swap else held,
                        *[x.value for x in queue[1:]],
                    ]
                    count["occupied_hold" if swap else "active"] += 1
    return count


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("atlas", type=Path)
    p.add_argument("confirmation", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    source = args.catalog.read_bytes()
    catalog = json.loads(gzip.decompress(source))
    assert sha256(args.atlas.read_bytes()).hexdigest() == catalog["atlas_sha256"]
    evaluation = args.confirmation.read_bytes()
    panels = json.loads(evaluation)
    seeds = {g["seed"] for name in ("selected", "paired_fit") for g in panels[name]}
    assert seeds == set(panels["seeds"]) and seeds.isdisjoint(catalog["seeds"])
    rules, env = shapes_and_kicks(), core()
    prefix_keys = registered(catalog, args.confirmation.parent, rules, env)
    edges, samples = verify_records(catalog, rules)
    cases = sample_core(samples, env, 5)
    report = dict(
        catalog_sha256=sha256(source).hexdigest(),
        confirmation_sha256=sha256(evaluation).hexdigest(),
        development_seeds=len(catalog["seeds"]),
        confirmation_seeds=len(seeds),
        development_core_keys=prefix_keys,
        scalar=dict(edges),
        core=dict(cases),
    )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report)


if __name__ == "__main__":
    main()
