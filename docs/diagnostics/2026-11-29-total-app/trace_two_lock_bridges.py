"""Join archived branches through one new intermediate board using legal locks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from timed_trace_envelope import GROUPS, ledger_sources
from trace_native_joins import envelope, joined, layouts, verify

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import holes, move_board, occupies_spawn_or_height
from retro_reentry import load_rollout
from visible_survival_audit import core, real_replay

BASE_SHA = "0257e438d8f8526bfd0c04262ed8303326bf82effdbbcdf833844113ea23713f"
ONE_STEP_SHA = "feb2604541552ab953d921c5a7dacf43c99862b51ecac774f9e735fb78e7050e"
ORIGINS = {"dev192": 605, "rep192": 302, "long512": 95, "confirm512": 36}
FIRST, SECOND = "bridge_first", "bridge_second"


def physical_next(state, keys, board, raw):
    _, cursor, held = state
    swapped = keys[0] == 1
    return (
        board,
        cursor + 1 + int(swapped and not held),
        raw[cursor] if swapped else held,
    )


def native_batches(states, raw, engine):
    states = tuple(states)
    for start in range(0, len(states), 128):
        chunk = states[start : start + 128]
        supply = [(raw[c], h, *raw[c + 1 : c + 6]) for _, c, h in chunk]
        result = engine.enumerate(
            [s[0] for s in chunk], supply, [4] * len(chunk), [-1] * len(chunk)
        )
        for offset, state in enumerate(chunk):
            yield (
                state,
                result,
                range(result.offsets[offset], result.offsets[offset + 1]),
            )


def certified_edge(origin, endpoint, geometry, keys, raw, scalar):
    board, cursor, held = origin
    piece = (held or raw[cursor + 1]) if keys[0] == 1 else raw[cursor]
    after, clears, spin = scalar(board, piece, keys)
    assert (clears, spin) == geometry
    assert physical_next(origin, keys, after, raw) == endpoint
    assert not occupies_spawn_or_height(after) and holes(after) <= 50


def branch_origins(layer):
    return [
        origin
        for origin, outgoing in layer.items()
        if len({endpoint for endpoint, _, _ in outgoing}) >= 2
    ]


def known_at(layers, terminal, index):
    if index == len(layers):
        return terminal
    here = set(layers[index])
    here.update(
        endpoint for arcs in layers[index - 1].values() for endpoint, _, _ in arcs
    )
    return here


def inject_bridges(layers, terminal, links, raw, engine, scalar):
    counts = Counter()
    for i in range(len(layers) - 1):
        origins = branch_origins(layers[i])
        if not origins:
            continue
        counts["eligible_origins"] += len(origins)
        excluded = {
            np.asarray(board, np.uint16).tobytes()
            for board, _, _ in known_at(layers, terminal, i + 1)
        }
        target_index = {
            (np.asarray(board, np.uint16).tobytes(), cursor, held): (
                board,
                cursor,
                held,
            )
            for board, cursor, held in known_at(layers, terminal, i + 2)
        }
        if not target_index:
            continue

        incoming = defaultdict(dict)
        for origin, batch, indices in native_batches(origins, raw, engine):
            for slot in indices:
                counts["first_moves"] += 1
                if batch.effects[slot, 4] or batch.boards[slot].tobytes() in excluded:
                    continue
                keys = lock_keys(batch.keys[slot].tolist())
                middle = physical_next(
                    origin, keys, tuple(batch.boards[slot].tolist()), raw
                )
                assert middle[2] == batch.next_pieces[slot, 1]
                geometry = int(batch.effects[slot, 2]), int(batch.moves[slot, -1])
                incoming[middle].setdefault((origin, *geometry), keys)
        counts["off_archive_intermediates"] += len(incoming)
        counts["off_archive_first_arcs"] += sum(map(len, incoming.values()))

        for middle, batch, indices in native_batches(incoming, raw, engine):
            outgoing = {}
            for slot in indices:
                counts["second_moves"] += 1
                if batch.effects[slot, 4]:
                    continue
                _, cursor, held = middle
                swapped = batch.keys[slot, 0] == 1
                target = target_index.get(
                    (
                        batch.boards[slot].tobytes(),
                        cursor + 1 + int(swapped and not held),
                        int(batch.next_pieces[slot, 1]),
                    )
                )
                if target is None:
                    continue
                geometry = int(batch.effects[slot, 2]), int(batch.moves[slot, -1])
                edge = (target, *geometry)
                if edge not in outgoing:
                    keys = lock_keys(batch.keys[slot].tolist())
                    certified_edge(middle, target, geometry, keys, raw, scalar)
                    outgoing[edge] = keys, SECOND
            if not outgoing:
                continue

            parents = incoming[middle]
            counts["joined_intermediates"] += 1
            counts["shared_intermediates"] += (
                len({origin for origin, _, _ in parents}) > 1
            )
            counts["first_join_arcs"] += len(parents)
            counts["second_join_arcs"] += len(outgoing)
            counts["physical_bridges"] += len(parents) * len(outgoing)
            target_layer = links[i + 1].setdefault(middle, {})
            assert not target_layer
            target_layer.update(outgoing)
            for (origin, clears, spin), keys in parents.items():
                certified_edge(origin, middle, (clears, spin), keys, raw, scalar)
                edge = (middle, clears, spin)
                assert edge not in links[i][origin]
                links[i][origin][edge] = keys, FIRST
    return counts


def core_verify(seed, path, score, rules, environment):
    replay = real_replay(
        dict(seed=seed, trajectory=[]),
        0,
        [keys for keys, _, _ in path],
        rules,
        environment,
    )
    for (_, _, target), played in zip(path, replay, strict=True):
        assert played["board"] == list(target[0]) and played["hold"] == target[2]
        assert not played["break_bank"]
    attack = sum(step["effect"][3] for step in replay)
    bank = payable(replay[-1]["effect"][0])
    assert attack + bank == score
    return dict(attack=attack, bank=bank, checked_locks=len(replay))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("frozen", type=Path)
    p.add_argument("one_step", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    frozen, old = (path.read_bytes() for path in (args.frozen, args.one_step))
    assert (
        sha256(frozen).hexdigest() == BASE_SHA
        and sha256(old).hexdigest() == ONE_STEP_SHA
    )
    frozen, old = map(json.loads, (frozen, old))
    assert old["source_sha256"] == BASE_SHA
    sources, hashes = ledger_sources(sources=frozen["sources"])
    assert hashes == frozen["sources"]
    anchors = {(g["group"], g["seed"]): g for g in old["games"]}
    assert set(anchors) == set(sources) and len(anchors) == 40

    engine, rules, environment = load_rollout(), shapes_and_kicks(), core()

    @lru_cache(maxsize=65536)
    def scalar(board, piece, keys):
        after, clears, spin, _ = move_board(board, piece, piece, keys, rules)
        return tuple(after), clears, spin

    tetrisenv = Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv"
    library = next(tetrisenv.glob("b2b_search*.so"), tetrisenv / "b2b_search.so")
    receipt = dict(
        frozen_sha256=BASE_SHA,
        one_step_sha256=ONE_STEP_SHA,
        rollout_sha256=sha256(library.read_bytes()).hexdigest(),
        expected_origins=ORIGINS,
        games=[],
    )
    partial = args.output.with_suffix(".partial")
    actual_origins = Counter()
    for (group, seed), entries in sources.items():
        anchor = anchors[group, seed]
        cap = GROUPS[group][2]
        raw = tuple(PIECES.index(piece) for piece in seed_draws(seed, cap + 10))
        layers, terminal = layouts(entries, cap, raw, scalar)
        links = []
        for i, layer in enumerate(layers):
            following = layers[i + 1] if i + 1 < cap else terminal
            augmented, _ = joined(layer, following, raw, engine)
            links.append(augmented)
        baseline, base_path = envelope(links, True)
        assert baseline == anchor["joined"]
        base_check = core_verify(seed, base_path, baseline, rules, environment)
        assert (base_check["attack"], base_check["bank"]) == (
            anchor["attack"],
            anchor["bank"],
        )

        counts = inject_bridges(layers, terminal, links, raw, engine, scalar)
        actual_origins[group] += counts["eligible_origins"]
        improved, path = envelope(links, True)
        assert improved >= baseline
        scalar_check = verify(raw, path, scalar)
        checked = core_verify(seed, path, improved, rules, environment)
        assert (scalar_check["attack"], scalar_check["bank"]) == (
            checked["attack"],
            checked["bank"],
        )
        first = [i + 1 for i, (_, tag, _) in enumerate(path) if tag == FIRST]
        second = [i + 1 for i, (_, tag, _) in enumerate(path) if tag == SECOND]
        assert [lock + 1 for lock in first] == second
        if improved > baseline:
            assert first
        receipt["games"].append(
            dict(
                group=group,
                seed=seed,
                cap=cap,
                counts=counts,
                frozen=anchor["frozen"],
                one_step=baseline,
                one_step_attack=base_check["attack"],
                one_step_bank=base_check["bank"],
                two_step=improved,
                goal_credit=(cap * 6 + 4) // 5,
                bridge_first_locks=first,
                bridge_second_locks=second,
                **scalar_check,
                **{
                    "real_key_locks": checked["checked_locks"],
                },
            )
        )
        partial.write_text(json.dumps(receipt, separators=(",", ":")) + "\n")
        print(
            group,
            seed,
            baseline,
            improved,
            counts["eligible_origins"],
            counts["physical_bridges"],
            len(first),
            flush=True,
        )
    assert dict(actual_origins) == ORIGINS
    assert "tensorflow" not in sys.modules
    partial.rename(args.output)


if __name__ == "__main__":
    main()
