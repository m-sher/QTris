"""Add verified public placement bridges to the recorded nonempty graph."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from chain_audit import assert_live, payable, shapes_and_kicks
from empirical_cycle_certificate import (
    D,
    MIRROR_PIECE,
    adjacency,
    board_mirror,
    components,
    graph,
    inputs,
    karp,
    key,
    potential,
    tight_cycle,
    topological,
    transitions,
    verify,
)
from empirical_t_rate import arrive, join, played_piece, reweight
from known_book_keycheck import core
from mcts_pc_options import lock_keys
from pc10_early_pc5 import draw_positions, public, read, replay
from retro_book import revealed
from retro_reentry import load_rollout

TYPED = "geometry_combo_hold"
GEOMETRY = "geometry"
TARGET = Fraction(6, 5)
NEAR = 3
TWO_PER_SEED = 3
MODELS = (
    (GEOMETRY, None),
    (TYPED, None),
    (TYPED, "phase"),
    (TYPED, "mask_match"),
    (TYPED, "exact"),
)


def board_bytes(board):
    return np.asarray(board, dtype=np.uint16).tobytes()


def views(board, combo, hold, mode):
    yield (
        board_bytes(board),
        combo if "combo" in mode else 0,
        hold if "hold" in mode else 0,
    )
    yield (
        board_bytes(board_mirror(board)),
        combo if "combo" in mode else 0,
        MIRROR_PIECE[hold] if "hold" in mode else 0,
    )


def start_nodes(rows, mode):
    lookup, keys = {}, {}
    for r in rows:
        for board, combo, held in (
            (r.before, r.combo, r.pieces_before[1]),
            (r.after, r.effect[1], r.pieces_after[1]),
        ):
            canonical = key(board, combo, held, mode)
            node = keys.setdefault(canonical, len(keys))
            for view in views(board, combo, held, mode):
                lookup[view] = node
    return lookup


def queues(games, typed, rules):
    positions, targets = {}, defaultdict(set)
    for game in games:
        states, raw, offsets = draw_positions(game, rules)
        recent = NEAR + 1
        for lock, (state, at, item) in enumerate(
            zip(states, offsets, game["trajectory"], strict=True), 1
        ):
            _, board, bank, combo, pieces, mask = state
            if item["decision_reason"].startswith("anytime_"):
                recent += 1
            else:
                recent = 0
            if bank < 4 or not any(board) or not pieces[1]:
                continue
            direct, reflected = views(board, combo, pieces[1], TYPED)
            if direct not in typed:
                continue
            positions[game["seed"], lock] = (state, raw[at:], 1 <= recent <= NEAR)
            targets[direct].add((pieces, mask))
            pm = tuple(MIRROR_PIECE[p] for p in pieces)
            mm = sum(
                1 << (MIRROR_PIECE[p] - 1) for p in range(1, 8) if mask & (1 << (p - 1))
            )
            targets[reflected].add((pm, mm))
    return positions, targets


def batch_moves(batch, index, bank, current, hold):
    for j in range(batch.offsets[index], batch.offsets[index + 1]):
        b, c, lines, attack, dead = map(int, batch.effects[j])
        if dead or b < bank or not batch.boards[j].any():
            continue
        keys = lock_keys(batch.keys[j].tolist())
        card = hold if keys[0] == 1 else current
        yield (
            batch.boards[j],
            int(batch.next_pieces[j][1]),
            keys,
            [b, c, lines, attack, 0],
            int(card == 6),
        )


def legal_witness(path, archive, seed, env, rules):
    state, raw, _ = archive
    board = state[1]
    try:
        for move in path:
            assert_live(move[0].tolist())
    except AssertionError:
        return None
    steps = [
        dict(board=move[0].tolist(), hold=move[1], keys=move[2], effect=move[3])
        for move in path
    ]
    replay(env, seed, public(state), raw, steps, board, rules)
    return steps


def scan(rows, positions, targets, typed, geometry, oldp, engine, env, rules, traces):
    _, e_typed = graph(rows, TYPED)
    _, e_geo = graph(rows, GEOMETRY)
    original = {
        (u, v, w, int(played_piece(row) == 6), 1)
        for (u, v, w), row in zip(e_typed, rows, strict=True)
    }
    chosen = defaultdict(list)
    roots = []
    surface_frequency = Counter(u for u, _, _ in e_typed)
    for i, r in enumerate(rows):
        loc = r.seed, r.lock
        if loc not in positions:
            continue
        roots.append(i)
        u, v, c = e_geo[i]
        tightness = oldp[v] - oldp[u] - 10 * (c - 3 * (played_piece(r) == 6)) + 7
        chosen[r.seed].append(
            (i, positions[loc][-1], tightness, surface_frequency[e_typed[i][0]])
        )
    two = set()
    for r in chosen.values():
        near = sorted((x for x in r if x[1]), key=lambda x: (-x[2], -x[3], x[0]))
        common = sorted(r, key=lambda x: (-x[3], -x[2], x[0]))
        two.update(x[0] for x in near[: TWO_PER_SEED - 1] + common[:1])
    two.update(
        i for i in roots if rows[i].seed == 1160623388 and 185 <= rows[i].lock <= 196
    )
    seen, results, counts = (
        {},
        [],
        Counter(
            roots=len(roots),
            near=sum(positions[rows[i].seed, rows[i].lock][-1] for i in roots),
            two_roots=len(two),
        ),
    )

    def admit(i, path):
        r = rows[i]
        state, raw, near = positions[r.seed, r.lock]
        after, held, _, effect, _ = path[-1]
        end = (after.tobytes(), effect[1], held)
        if end not in typed:
            return
        d = len(path)
        counts[f"joins_{d}"] += 1
        credit = sum(m[3][3] for m in path) + payable(effect[0]) - payable(r.bank)
        ts = sum(m[4] for m in path)
        signature = e_typed[i][0], typed[end], credit, ts, d
        if signature in original:
            return
        if d == 2:
            mid, hand, _, result, t = path[0]
            middle = typed.get((mid.tobytes(), result[1], hand))
            gained = result[3] + payable(result[0]) - payable(r.bank)
            if (e_typed[i][0], middle, gained, t, 1) in original and (
                middle,
                typed[end],
                credit - gained,
                ts - t,
                1,
            ) in original:
                counts["archived_only_2"] += 1
                return
        counts[f"unobserved_placements_{d}"] += 1
        next_mask = revealed(state[-1], raw[6 : 6 + d])
        pieces = raw[d], held, *raw[d + 1 : d + 6]
        matches = targets.get(end, ())
        phase = any(m.bit_count() == next_mask.bit_count() for _, m in matches)
        mask_match = any(m == next_mask for _, m in matches)
        exact = (pieces, next_mask) in matches
        factual = traces[r.seed][r.lock - 1 : r.lock - 1 + d]
        if len(factual) < d:
            return
        factual_credit = (
            sum(m["effect"][3] for m in factual)
            + payable(factual[-1]["effect"][0])
            - payable(r.bank)
        )
        stock_delta = sum(int(x).bit_count() for x in after) - sum(
            x.bit_count() for x in factual[-1]["board"]
        )
        adjusted_tenths = 10 * (credit - factual_credit) + 3 * stock_delta
        quality = (exact, mask_match, phase, near, adjusted_tenths)
        indexed = seen.get(signature)
        if indexed is not None and quality <= indexed[1]:
            return
        steps = legal_witness(path, positions[r.seed, r.lock], r.seed, env, rules)
        if not steps:
            counts["live_check_rejected"] += 1
            return
        u, v = e_geo[i][0], geometry[after.tobytes(), 0, 0]
        surplus = oldp[u] - oldp[v] + 10 * (credit - 3 * ts) - 7 * d
        record = dict(
            root=i,
            seed=r.seed,
            lock=r.lock,
            near_exit=near,
            typed=signature[:2],
            geometry=(u, v),
            credit=credit,
            ts=ts,
            phase=phase,
            mask_match=mask_match,
            exact=exact,
            after_pieces=pieces,
            after_mask=next_mask,
            slack_violation=surplus,
            factual_credit=factual_credit,
            stock_delta=stock_delta,
            adjusted_tenths=adjusted_tenths,
            steps=steps,
        )
        at = len(results) if indexed is None else indexed[0]
        if indexed is None:
            results.append(record)
        else:
            results[at] = record
        seen[signature] = at, quality

    for first in range(0, len(roots), 32):
        group = roots[first : first + 32]
        states = [rows[i] for i in group]
        batch = engine.enumerate(
            [s.before for s in states],
            [s.pieces_before for s in states],
            [s.bank for s in states],
            [s.combo for s in states],
        )
        for j, i in enumerate(group):
            r = rows[i]
            paths = list(
                batch_moves(batch, j, r.bank, r.pieces_before[0], r.pieces_before[1])
            )
            for path in paths:
                admit(i, (path,))
            if i not in two or not paths:
                continue
            state, raw, _ = positions[r.seed, r.lock]
            second = engine.enumerate(
                [p[0] for p in paths],
                [(raw[1], p[1], *raw[2:6], 1) for p in paths],
                [p[3][0] for p in paths],
                [p[3][1] for p in paths],
            )
            for m, p in enumerate(paths):
                for after in batch_moves(second, m, p[3][0], raw[1], p[1]):
                    admit(i, (p, after))
    for path in results:
        d = len(path["steps"])
        counts[f"verified_paths_{d}"] += 1
        counts[f"verified_locks_{d}"] += d
        counts[f"phase_paths_{d}"] += path["phase"]
        counts[f"mask_paths_{d}"] += path["mask_match"]
        counts[f"full_public_paths_{d}"] += path["exact"]
        counts[f"violate_old_potential_{d}"] += path["slack_violation"] > 0
        counts[f"near_exit_paths_{d}"] += path["near_exit"]
        counts[f"positive_adjusted_near_exit_{d}"] += (
            path["near_exit"] and path["adjusted_tenths"] > 0
        )
    return results, counts, sorted(two)


def augment(rows, paths, mode, filter_name):
    n, edges = graph(rows, mode)
    ts = [int(played_piece(r) == 6) for r in rows]
    origins = [None] * len(ts)
    for i, p in enumerate(paths):
        if filter_name and not p[filter_name]:
            continue
        u, v = p["typed" if mode == TYPED else "geometry"]
        if len(p["steps"]) == 2:
            edges.append((u, n, 0))
            ts.append(0)
            origins.append(i)
            u, n = n, n + 1
        edges.append((u, v, p["credit"]))
        ts.append(p["ts"])
        origins.append(i)
    return n, edges, ts, origins


def bounds(n, edges, ts, origins, prices):
    out, rev = adjacency(n, edges, range(len(edges)))
    groups, labels = components(out, rev)
    by_scc = defaultdict(list)
    for i, (u, v, _) in enumerate(edges):
        if labels[u] == labels[v]:
            by_scc[labels[u]].append(i)
    if not by_scc:
        return dict(order=topological(out, rev))
    samples = []
    for price in prices:
        priced = reweight(edges, ts, price)
        upper = max(
            karp(groups[k], [priced[i] for i in part]) for k, part in by_scc.items()
        )
        p = potential(n, priced, upper)
        path = tight_cycle(n, priced, upper, p)
        actual = upper / price.denominator + price / 7
        assert all(
            p[v] - p[u] >= upper.denominator * w - upper.numerator for u, v, w in priced
        )
        samples.append(
            dict(
                price=[price.numerator, price.denominator],
                upper=[actual.numerator, actual.denominator],
                priced_upper=[upper.numerator, upper.denominator],
                potential=p,
                cycle=path,
                cycle_locks=len(path),
                cycle_credit=sum(edges[i][2] for i in path),
                cycle_ts=sum(ts[i] for i in path),
                cycle_component=labels[edges[path[0]][0]],
                added_paths=sorted(
                    {origins[i] for i in path if origins[i] is not None}
                ),
            )
        )
    return dict(sccs=len(by_scc), samples=samples)


def certify_mixture(n, edges, ts, origins, paths, baseline_high, dual):
    low = dual["cycle"]
    high_start, low_start = (edges[p[0]][0] for p in (baseline_high, low))
    outgoing = [[] for _ in range(n)]
    for i, (u, _, _) in enumerate(edges):
        origin = origins[i]
        if origin is None or len(paths[origin]["steps"]) == 1:
            outgoing[u].append(i)
    proof = dict(
        higher_t=baseline_high,
        lower_t=low,
        high_to_low=join(edges, high_start, low_start, outgoing),
        low_to_high=join(edges, low_start, high_start, outgoing),
    )
    return proof | verify_mixture(edges, ts, origins, paths, proof, dual)


def verify_mixture(edges, ts, origins, paths, proof, dual):
    price = Fraction(*dual["price"])
    upper = Fraction(*dual["upper"])
    weighted = reweight(edges, ts, price)
    totals = Counter()
    for label, copies in (("higher_t", 9), ("lower_t", 1)):
        cycle = proof[label]
        start = edges[cycle[0]][0]
        assert arrive(edges, cycle, start) == start
        assert Fraction(sum(weighted[i][2] for i in cycle), len(cycle)) == Fraction(
            *dual["priced_upper"]
        )
        totals.update(
            locks=copies * len(cycle),
            credit=copies * sum(edges[i][2] for i in cycle),
            ts=copies * sum(ts[i] for i in cycle),
        )
    higher, lower = (edges[proof[k][0]][0] for k in ("higher_t", "lower_t"))
    assert arrive(edges, proof["high_to_low"], higher) == lower
    assert arrive(edges, proof["low_to_high"], lower) == higher
    for label in ("higher_t", "lower_t", "high_to_low", "low_to_high"):
        assert all(
            origins[i] is None or len(paths[origins[i]]["steps"]) == 1
            for i in proof[label]
        )
    assert Fraction(totals["ts"], totals["locks"]) == Fraction(1, 7)
    assert Fraction(totals["credit"], totals["locks"]) == upper < TARGET
    return dict(totals)


def verify_models(rows, paths, saved):
    for mode, filter_name in MODELS:
        proof = saved[f"{mode}/{filter_name or 'all'}"]
        n, edges, ts, origins = augment(rows, paths, mode, filter_name)
        if "order" in proof:
            rank = {v: i for i, v in enumerate(proof["order"])}
            assert len(proof["order"]) == n and set(rank) == set(range(n))
            assert all(rank[u] < rank[v] for u, v, _ in edges)
            continue
        for item in proof["samples"]:
            price = Fraction(*item["price"])
            rate = Fraction(*item["priced_upper"])
            p = item["potential"]
            assert len(p) == n and all(type(v) is int for v in p)
            weighted = reweight(edges, ts, price)
            assert all(
                p[v] - p[u] >= rate.denominator * w - rate.numerator
                for u, v, w in weighted
            )
            cycle = item["cycle"]
            for first, second in zip(cycle, cycle[1:] + cycle[:1], strict=True):
                assert weighted[first][1] == weighted[second][0]
            assert Fraction(sum(weighted[i][2] for i in cycle), len(cycle)) == rate
            assert rate / price.denominator + price / 7 == Fraction(*item["upper"])
            assert sum(edges[i][2] for i in cycle) == item["cycle_credit"]
            assert sum(ts[i] for i in cycle) == item["cycle_ts"]
            assert (
                sorted({origins[i] for i in cycle if origins[i] is not None})
                == item["added_paths"]
            )
        if mode == GEOMETRY:
            dual = next(r for r in proof["samples"] if r["price"] == [7, 3])
            mix = proof["mixture"]
            result = verify_mixture(edges, ts, origins, paths, mix, dual)
            assert result == {k: mix[k] for k in result}


def audit_paths(rows, paths, positions, targets, typed, geo, oldp, env, rules):
    for item in paths:
        root = rows[item["root"]]
        seed, lock = item["seed"], item["lock"]
        state, raw, near = positions[seed, lock]
        route = item["steps"]
        end = route[-1]
        assert (root.seed, root.lock, root.before) == (seed, lock, tuple(state[1]))
        assert near == item["near_exit"] and 1 <= len(route) <= 2
        assert replay(env, seed, public(state), raw, route, state[1], rules) == len(
            route
        )
        actual_t, held = 0, state[4][1]
        for i, move in enumerate(route):
            keys = lock_keys(move["keys"])
            actual_t += (held if keys[0] == 1 else raw[i]) == 6
            held = move["hold"]
        credit = (
            sum(move["effect"][3] for move in route)
            + payable(end["effect"][0])
            - payable(root.bank)
        )
        start_key = board_bytes(root.before), root.combo, state[4][1]
        end_key = board_bytes(end["board"]), end["effect"][1], held
        assert [typed[start_key], typed[end_key]] == item["typed"]
        u, v = geo[start_key[0], 0, 0], geo[end_key[0], 0, 0]
        assert [u, v] == item["geometry"]
        assert (credit, actual_t) == (item["credit"], item["ts"])
        assert (
            oldp[u] - oldp[v] + 10 * (credit - 3 * actual_t) - 7 * len(route)
            == item["slack_violation"]
        )
        d = len(route)
        mm = revealed(state[-1], raw[6 : 6 + d])
        queue = raw[d], held, *raw[d + 1 : d + 6]
        assert list(queue) == item["after_pieces"] and mm == item["after_mask"]
        possible = targets.get(end_key, ())
        assert item["phase"] == any(
            m.bit_count() == mm.bit_count() for _, m in possible
        )
        assert item["mask_match"] == any(m == mm for _, m in possible)
        assert item["exact"] == ((queue, mm) in possible)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--rescore", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    proof_path = a.out.with_name(a.out.name.removesuffix(".json.gz") + "_proof.json.gz")
    fresh = D / "fork_projection_fresh512_08.json"
    directory = Path(__file__).resolve().parent
    certificate = directory / "empirical_cycle_selected01.json.gz"
    original = json.loads(gzip.decompress(certificate.read_bytes()))
    prices = json.loads(
        gzip.decompress(
            (directory / "empirical_t_rate_selected01.json.gz").read_bytes()
        )
    )
    source = [*inputs(), (fresh, "selected", original["cohorts"][-1]["sha256"])]
    env, rules = core(), shapes_and_kicks()
    rows, cohorts = transitions(source, env, rules)
    verify(rows, GEOMETRY, original["proofs"][GEOMETRY])
    manifest = dict(
        cohorts=cohorts,
        source_edges=len(rows),
        geometry_sha256=sha256(certificate.read_bytes()).hexdigest(),
    )
    typed = start_nodes(rows, TYPED)
    geo = start_nodes(rows, GEOMETRY)
    games = [game for path, arm, _ in source for game in read(path)[arm or "episodes"]]
    positions, targets = queues(games, typed, rules)
    p_old = prices["proof"]["node_potential"]
    if a.rescore or a.verify:
        archived = json.loads(
            gzip.decompress((a.out if a.verify else a.rescore).read_bytes())
        )
        if archived["manifest"] != manifest:
            raise ValueError("Source mismatch")
        paths, counts, two = (archived[k] for k in ("paths", "counts", "two"))
        audit_paths(rows, paths, positions, targets, typed, geo, p_old, env, rules)
        if a.verify:
            saved = json.loads(gzip.decompress(proof_path.read_bytes()))
            verify_models(rows, paths, saved)
            print("Verified", len(paths), "bridges and all graph edges", flush=True)
            return
    else:
        paths, counts, two = scan(
            rows,
            positions,
            targets,
            typed,
            geo,
            p_old,
            load_rollout(),
            env,
            rules,
            {g["seed"]: g["trajectory"] for g in games},
        )
    print("census", counts, flush=True)
    result = dict(manifest=manifest, paths=paths, counts=counts, two=two)
    with a.out.open("xb") as f:
        f.write(
            gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0)
        )
    if "tensorflow" in sys.modules:
        raise ValueError("CPU audit imported TensorFlow")
    scored = {}
    for mode, method in MODELS:
        name = f"{mode}/{method or 'all'}"
        args = augment(rows, paths, mode, method)
        selected = (
            (Fraction(0), Fraction(3), Fraction(7, 3))
            if mode == GEOMETRY
            else (Fraction(0), Fraction(3))
        )
        value = bounds(*args, selected)
        if mode == GEOMETRY:
            value["mixture"] = certify_mixture(
                *args, paths, prices["proof"]["high"]["edges"], value["samples"][-1]
            )
        scored[name] = value
        print(
            name,
            [
                (
                    v["price"],
                    v["upper"],
                    v["cycle_locks"],
                    v["cycle_credit"],
                    v["cycle_ts"],
                    len(v["added_paths"]),
                )
                for v in value.get("samples", [])
            ],
            flush=True,
        )
    with proof_path.open("xb") as f:
        f.write(
            gzip.compress(json.dumps(scored, separators=(",", ":")).encode(), mtime=0)
        )


if __name__ == "__main__":
    main()
