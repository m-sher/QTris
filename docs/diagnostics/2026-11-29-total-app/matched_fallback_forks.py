"""Estimate continuation ranking from public key traces that fork at the same state."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from pc_patterns.chain_audit import (
    PIECES,
    assert_live,
    landing,
    payable,
    score,
    seed_draws,
    shapes_and_kicks,
)


HERE = Path(__file__).resolve().parent
HORIZONS = (8, 16, 32)
FULL = 1023
FALLBACK = {"anytime_mcts", "mcts_keep", "mcts_inactive"}
PREFIXES = (
    "distilled_",
    "expert128_",
    "mcts_pcprior",
    "oracle_",
    "pcprior",
    "public_closed",
    "public_finish",
)
ALIASES = {
    "public_closed_v2_finish_salvage_anytime256_16": "finish_salvage",
    "public_finish_salvage_completed16": "finish_salvage",
    "public_finish_salvage_resume_seed262819406": "finish_salvage",
    "public_finish_salvage_replication_08": "finish_salvage",
    "public_finish_salvage_long512_08": "finish_salvage",
    "public_closed_v2_repair_anytime256_fresh08": "opening_repair",
    "public_closed_v2_repair_anytime256_heldout08": "opening_repair",
    "public_closed_v2_warm0_anytime256_fresh08": "opening_warm0",
    "public_closed_v2_warm0_anytime256_heldout08": "opening_warm0",
    "public_closed_lookup_anytime256_fresh08": "opening_lookup",
    "public_closed_lookup_anytime256_heldout08": "opening_lookup",
    "pcprior0_anytime_heldout16leaves_08": "mcts_256_16_88",
}
FEATURES = (
    "first_credit",
    "first_rows",
    "first_payable_delta",
    "first_combo_count",
    "hold_t",
    "stock",
    "height",
    "holes",
    "covered_cells_above_holes",
    "bumpiness",
    "occupied_columns",
    "well_depth",
    "row_density",
    "t_single_slots",
    "t_double_slots",
    "t_ready_slot_score",
    "empty",
    "pc_one_lock_geometric",
    "pc_column_deficit",
)
EDGE = (0, 1, 2, 3, 4)
GEOMETRY = (*EDGE, *range(6, len(FEATURES)))
T_SLOT = (13, 14, 15)
PC = (16, 17, 18)


def natural(keys):
    hard = keys.index(10)
    assert len(keys) == 15 and keys.count(10) == 1
    assert keys[hard + 1 :] == [11] * (14 - hard)
    assert keys.count(1) == int(keys[0] == 1) and 11 not in keys[:hard]
    return tuple(keys[: hard + 1])


def replay(game, rules):
    events = game["trajectory"]
    raw = tuple(map(PIECES.index, seed_draws(game["seed"], len(events) + 9)))
    board = (0,) * 40
    bank = combo = -1
    cursor = hold = total = 0
    result = []
    for event in events:
        known = raw[cursor : cursor + 6]
        assert event["pieces_before"] == [known[0], hold, *known[1:]]
        keys = natural(event["keys"])
        swap = keys[0] == 1
        kind = (hold or known[1]) if swap else known[0]
        root = (cursor, board, hold, bank, combo, known)
        cursor += 1 + int(swap and not hold)
        hold = known[0] if swap else hold
        next_raw = raw[cursor : cursor + 6]
        assert event["pieces_after"] == [next_raw[0], hold, *next_raw[1:]]
        descriptor, cells = landing(board, kind, keys[swap:], rules)
        after = list(board)
        for y, x in cells:
            assert not after[y] & (1 << x)
            after[y] |= 1 << x
        partial = tuple(row for row in after if row != FULL)
        lines = 40 - len(partial)
        board = (0,) * lines + partial
        (bank, combo, attack), _, _ = score(
            lines, descriptor[-1], not any(board), bank, combo
        )
        assert event["board"] == list(board)
        assert event["effect"] == [bank, combo, lines, attack, 0]
        assert bank >= root[3]
        assert_live(board)
        total += attack
        action = (board, hold, bank, combo, lines, attack, cursor - root[0])
        result.append((root, action, keys, event.get("decision_reason")))
    assert len(result) == game["locks"]
    assert total == game["realized_attack"] and bank == game["terminal_bank"]
    return result


def matching_game_profile(name, arm):
    outside_book = arm == "control_episodes" or not name.startswith(
        ("public_closed", "public_finish")
    )
    if arm == "control_episodes":
        return "mcts_256_16_88", "mcts"
    return ALIASES.get(name, name), "mcts" if outside_book else "hybrid"


def load_sources(paths):
    roots = defaultdict(list)
    sources = {}
    rejects = []
    stats = Counter()
    rules = shapes_and_kicks()
    for path in paths:
        data = path.read_bytes()
        content = json.loads(data)
        if not isinstance(content, dict) or not content.get("sims"):
            continue
        for arm in ("episodes", "control_episodes"):
            games = content.get(arm, [])
            seeds = content.get("seeds")
            if seeds and len(games) < len(seeds):
                continue
            variant, family = matching_game_profile(path.stem, arm)
            for game in games:
                events = game.get("trajectory")
                if not events or "pieces_before" not in events[0]:
                    continue
                if game.get("own_death") or game.get("breaks") or game.get("censored"):
                    stats["episode_filtered_by_survival"] += 1
                    continue
                try:
                    keyplay = replay(game, rules)
                except (AssertionError, IndexError, KeyError, ValueError) as err:
                    line = err.__traceback__
                    while line.tb_next:
                        line = line.tb_next
                    rejects.append([path.name, arm, game["seed"], line.tb_lineno])
                    continue
                times = game.get("timings", ())
                timely = (
                    content.get("enforce_deadline") is True
                    and len(times) == len(events)
                    and all(0 < t <= 100 for t in times)
                    and not game.get("misses")
                )
                source = sources.setdefault(
                    path.name, {"sha256": sha256(data).hexdigest(), "episodes": 0}
                )
                source["episodes"] += 1
                stats["verified_episodes"] += 1
                stats["verified_locks"] += len(events)
                stats["timely_episodes"] += timely
                action_path = tuple(a for _, a, _, _ in keyplay)
                reason_path = tuple(reason for *_, reason in keyplay)
                if family == "mcts" and all(r is None for r in reason_path):
                    reason_path = ("anytime_mcts",) * len(reason_path)
                for i, (root, _, keys, _) in enumerate(keyplay):
                    if (
                        reason_path[i] not in FALLBACK
                        or not any(root[1])
                        or i + min(HORIZONS) > len(events)
                    ):
                        continue
                    roots[game["seed"], i, root].append(
                        (
                            action_path[i : i + max(HORIZONS)],
                            keys,
                            reason_path[i : i + max(HORIZONS)],
                            variant,
                            family,
                            timely,
                            (path.name, arm),
                        )
                    )
    return roots, sources, stats, rejects, rules


def shape_signature(cells):
    if not cells:
        return ()
    y0, x0 = (min(values) for values in zip(*cells, strict=True))
    return tuple(sorted((y - y0, x - x0) for y, x in cells))


def corner_flags(board, y, x):
    return 1 if not 0 <= y < 40 or not 0 <= x < 10 else int(bool(board[y] & (1 << x)))


def tspin_slots(board, shapes):
    highest = next((i for i, row in enumerate(board) if row), 40)
    singles = doubles = 0
    for rot, cells in enumerate(shapes[6]):
        for y in range(max(0, highest - 2), 39):
            for x in range(-1, 9):
                filled = defaultdict(int)
                for dy, dx in cells:
                    row, col = y + dy, x + dx
                    if corner_flags(board, row, col):
                        break
                    filled[row] |= 1 << col
                else:
                    clears = sum(
                        board[ry] | mask == FULL for ry, mask in filled.items()
                    )
                    if not clears:
                        continue
                    corners = tuple(
                        corner_flags(board, y + dy, x + dx)
                        for dy, dx in ((0, 0), (0, 2), (2, 2), (2, 0))
                    )
                    if sum(corners) >= 3 and corners[rot] and corners[(rot + 1) % 4]:
                        singles += clears == 1
                        doubles += clears == 2
    return singles, doubles


def after_features(root, action, shapes):
    _, _, _, before_bank, _, known = root
    board, hold, bank, combo, lines, attack, advance = action
    visible = known[advance:]
    stock = sum(mask.bit_count() for mask in board)
    columns = [
        tuple(i for i, row in enumerate(board) if row & (1 << x)) for x in range(10)
    ]
    height = [40 - c[0] if c else 0 for c in columns]
    holes = sum(h - len(c) for h, c in zip(height, columns, strict=True))
    cells_above = 0
    for x, column in enumerate(columns):
        if column:
            last_hole = max(
                (y for y in range(column[0], 40) if not board[y] & (1 << x)),
                default=-1,
            )
            cells_above += sum(y < last_hole for y in column)
    bump = sum(abs(a - b) for a, b in zip(height, height[1:]))
    wells = sum(
        max(0, min(a, b) - h)
        for a, h, b in zip((40, *height), height, (*height[1:], 40))
    )
    singles, doubles = tspin_slots(board, shapes)
    supply = ([hold] if hold else []) + list(visible)
    t_distance = supply.index(6) if 6 in supply else len(supply)
    covers = [
        (y, x)
        for y, row in enumerate(board)
        if row
        for x in range(10)
        if not row & (1 << x)
    ]
    next_options = (visible[0], hold or visible[1])
    one_lock_pc = len(covers) == 4 and any(
        shape_signature(covers) == shape_signature(cells)
        for kind in next_options
        for cells in shapes[kind]
    )
    targets = [
        (stock + 4 * n) // 10
        for n in range(1, len(visible) + 1)
        if (stock + 4 * n) % 10 == 0
    ]
    deficits = [
        max(0, sum(bool(row) for row in board) - rows)
        + sum(max(0, len(column) - rows) for column in columns)
        for rows in targets
    ]
    delta = payable(bank) - payable(before_bank)
    return (
        attack + delta,
        lines,
        delta,
        max(combo + 1, 0),
        int(hold == 6),
        stock,
        max(height),
        holes,
        cells_above,
        bump,
        sum(bool(c) for c in columns),
        wells,
        max(row.bit_count() for row in board),
        singles,
        doubles,
        (singles + 2 * doubles) / (1 + t_distance),
        int(not stock),
        int(one_lock_pc),
        min(deficits, default=10),
    )


def mode_filter(bank, variants_a, variants_b, pair):
    return {
        "same_variant": bool(variants_a & variants_b),
        "mature": bank >= 4,
        "same_first_rows": pair["x"][1] == 0,
        "same_first_rows_no_assists": pair["x"][1] == 0 and pair["no_assists"],
        "both_build": pair["first_rows"] == [0, 0],
        "all_fallback": pair["no_assists"],
        "mixed_family": pair["family"] == "mixed",
    }


def score_at_rejoin(path_a, path_b):
    draw_a = draw_b = attack = 0
    for first, second in zip(path_a, path_b, strict=True):
        draw_a += first[6]
        draw_b += second[6]
        attack += first[5] - second[5]
        if draw_a == draw_b and first[:4] == second[:4]:
            return attack
    return None


def make_pairs(roots, horizon, shapes, timely, family=None):
    pairs = []
    repeated = 0
    for (seed, lock, root), occurrences in roots.items():
        groups = defaultdict(dict)
        for path, keys, reasons, variant, kind, on_time, source in occurrences:
            if on_time != timely or len(path) < horizon or (family and kind != family):
                continue
            path = path[:horizon]
            record = groups[path[0]].setdefault(
                path,
                {
                    "keys": keys,
                    "variants": set(),
                    "families": set(),
                    "assist": [],
                    "source": source,
                },
            )
            repeated += bool(record["variants"])
            record["variants"].add(variant)
            record["families"].add(kind)
            record["assist"].append(any(r not in FALLBACK for r in reasons[:horizon]))
        if len(groups) < 2:
            continue
        action_pairs = list(combinations(sorted(groups), 2))
        computed = {action: after_features(root, action, shapes) for action in groups}
        for first, second in action_pairs:
            mass = 1 / (len(action_pairs) * len(groups[first]) * len(groups[second]))
            for p, a in groups[first].items():
                for q, b in groups[second].items():
                    attack = sum(action[5] for action in p) - sum(
                        action[5] for action in q
                    )
                    rows = sum(action[4] for action in p) - sum(
                        action[4] for action in q
                    )
                    reward = attack + payable(p[-1][2]) - payable(q[-1][2])
                    assert (
                        sum(map(int.bit_count, q[-1][0]))
                        - sum(map(int.bit_count, p[-1][0]))
                        == 10 * rows
                    )
                    x = np.subtract(computed[first], computed[second]).tolist()
                    v = Counter({key: 1 / len(a["variants"]) for key in a["variants"]})
                    v.subtract({key: 1 / len(b["variants"]) for key in b["variants"]})
                    families = a["families"] | b["families"]
                    rejoined_reward = score_at_rejoin(p, q)
                    pair = {
                        "seed": seed,
                        "lock": lock + 1,
                        "draw": root[0],
                        "mass": mass,
                        "x": x,
                        "variants": dict(sorted(v.items())),
                        "provenance": [sorted(a["variants"]), sorted(b["variants"])],
                        "family": next(iter(families))
                        if len(families) == 1
                        else "mixed",
                        "reward": reward,
                        "attack": attack,
                        "rows": rows,
                        "first_rows": [first[4], second[4]],
                        "keys": [a["keys"], b["keys"]],
                        "sources": [a["source"], b["source"]],
                        "no_assists": not any(a["assist"] + b["assist"]),
                        "rejoin": rejoined_reward is not None,
                        "rejoined_reward": rejoined_reward,
                    }
                    pair.update(
                        mode_filter(root[3], a["variants"], b["variants"], pair)
                    )
                    pairs.append(pair)
    return pairs, repeated


def seed_weights(data):
    seeds = defaultdict(float)
    for row in data:
        seeds[row["seed"]] += row["mass"]
    return np.array([row["mass"] / seeds[row["seed"]] for row in data])


def fit(train_x, train_y, weights, test_x, unscaled=0):
    w = weights / weights.sum()
    scales = np.sqrt(w @ (train_x**2))
    scales = np.maximum(scales, 0.05)
    if unscaled:
        scales[-unscaled:] = 1
    x = train_x / scales
    normal = (x.T * w) @ x
    normal.flat[:: len(normal) + 1] += 0.15
    beta = np.linalg.solve(normal, (x.T * w) @ train_y)
    return (test_x / scales) @ beta


def performance(data, y, predicted, indices):
    indices = indices[np.isfinite(predicted[indices])]
    if not len(indices):
        return {}
    keys = tuple(data[i] for i in indices)
    w = seed_weights(keys)
    y, predicted = y[indices], predicted[indices]
    decisive = y != 0
    wins = np.where(
        np.abs(predicted) <= 1e-10,
        0.5,
        (np.sign(predicted) == np.sign(y)).astype(float),
    )
    seeds = sorted({row["seed"] for row in keys})
    per_seed = []
    for seed in seeds:
        eligible = np.array([row["seed"] == seed for row in keys]) & decisive
        if eligible.any():
            per_seed.append(float(np.average(wins[eligible], weights=w[eligible])))
    rng = np.random.default_rng(3392)
    if per_seed:
        draws = rng.choice(per_seed, size=(1000, len(per_seed)), replace=True)
        ci = np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()
    else:
        ci = None
    return {
        "pair_paths": len(keys),
        "roots": len({(r["seed"], r["lock"], r["draw"]) for r in keys}),
        "seeds": len(seeds),
        "decisive_weight": float(np.average(decisive, weights=w)),
        "accuracy": float(np.mean(per_seed)) if per_seed else None,
        "seed_bootstrap_95": ci,
        "mae": float(np.average(abs(y - predicted), weights=w)),
    }


def fit_unseen_variants(data, x, y, folds):
    provenance = [set().union(*map(set, row["provenance"])) for row in data]
    windows = defaultdict(list)
    for i, variants in enumerate(provenance):
        windows[(folds[i], frozenset(variants))].append(i)
    estimates = np.full(len(y), np.nan)
    for (fold, excluded), test in windows.items():
        train = [
            i
            for i, variants in enumerate(provenance)
            if folds[i] != fold and excluded.isdisjoint(variants)
        ]
        training_rows = [data[i] for i in train]
        if len({row["seed"] for row in training_rows}) < 8:
            continue
        estimates[test] = fit(x[train], y[train], seed_weights(training_rows), x[test])
    return estimates


def assess(data, rates):
    if not data:
        return {}
    base = np.array([r["x"] for r in data])
    variants = sorted({k for r in data for k in r["variants"]})
    conf = np.array([[r["variants"].get(v, 0) for v in variants] for r in data])
    seeds = np.array([r["seed"] for r in data])
    seed_list = sorted(set(seeds), key=lambda n: sha256(str(n).encode()).digest())
    assignment = {int(n): i % 5 for i, n in enumerate(seed_list)}
    folds = np.array([assignment[s] for s in seeds])
    predictions = {}
    for rate in rates:
        y = np.array([r["reward"] - rate * r["rows"] for r in data])
        scores = {}
        for name, x, unc in (
            ("variant", conf, len(variants)),
            ("edge", base[:, EDGE], 0),
            ("board", base[:, GEOMETRY], 0),
            ("variant_edge", np.column_stack((base[:, EDGE], conf)), len(variants)),
            (
                "variant_board",
                np.column_stack((base[:, GEOMETRY], conf)),
                len(variants),
            ),
            ("holes", -base[:, 7], 0),
            ("stock", -base[:, 5], 0),
            ("t_slots", base[:, 15], 0),
            ("pc_one", base[:, 17], 0),
            ("current_credit", base[:, 0] - rate * base[:, 1], 0),
        ):
            if x.ndim == 1:
                scores[name] = x
                continue
            pred = np.zeros(len(y))
            for fold in sorted(set(folds)):
                train = np.flatnonzero(folds != fold)
                test = np.flatnonzero(folds == fold)
                if train.size:
                    weights = seed_weights([data[i] for i in train])
                    pred[test] = fit(x[train], y[train], weights, x[test], unc)
            scores[name] = pred
        for name, columns in (
            ("without_holes", tuple(i for i in GEOMETRY if i not in (7, 8))),
            ("without_t_slots", tuple(i for i in GEOMETRY if i not in T_SLOT)),
            ("without_pc", tuple(i for i in GEOMETRY if i not in PC)),
            ("variant_geometry", tuple(i for i in GEOMETRY if i not in EDGE)),
        ):
            if rate != 3:
                continue
            x = np.column_stack((base[:, columns], conf))
            pred = np.zeros(len(y))
            for fold in sorted(set(folds)):
                train = np.flatnonzero(folds != fold)
                test = np.flatnonzero(folds == fold)
                if train.size:
                    weights = seed_weights([data[i] for i in train])
                    pred[test] = fit(
                        x[train], y[train], weights, x[test], len(variants)
                    )
            scores[name] = pred
        if rate == 3:
            scores["unseen_variants_edge"] = fit_unseen_variants(
                data, base[:, EDGE], y, folds
            )
            scores["unseen_variants_board"] = fit_unseen_variants(
                data, base[:, GEOMETRY], y, folds
            )
        result = {}
        for name in (
            "all",
            "same_variant",
            "mature",
            "same_first_rows",
            "same_first_rows_no_assists",
            "both_build",
            "all_fallback",
            "mixed_family",
            "rejoin",
        ):
            ix = np.array(
                [i for i, d in enumerate(data) if name == "all" or d.get(name)], int
            )
            if len(ix):
                result[name] = {
                    label: performance(data, y, pred, ix)
                    for label, pred in scores.items()
                }
        predictions[rate] = result
    rejoined = [row for row in data if row["rejoin"]]
    distinct_rejoin = [row for row in rejoined if row["rejoined_reward"]]
    return {
        "folds": assignment,
        "metrics": predictions,
        "exact_rejoin": {
            "path_pairs": len(rejoined),
            "decisive_path_pairs": len(distinct_rejoin),
            "decisive_roots": len({(r["seed"], r["lock"]) for r in distinct_rejoin}),
            "decisive_seeds": len({r["seed"] for r in distinct_rejoin}),
        },
    }


def cross_family(hybrid, mcts):
    results = {}
    for label, train_pool, test_pool in (
        ("hybrid_to_mcts", hybrid, mcts),
        ("mcts_to_hybrid", mcts, hybrid),
    ):
        if not train_pool or not test_pool:
            continue
        train_base = np.array([r["x"] for r in train_pool])
        test_base = np.array([r["x"] for r in test_pool])
        y_train = np.array([r["reward"] - 3 * r["rows"] for r in train_pool])
        y_test = np.array([r["reward"] - 3 * r["rows"] for r in test_pool])
        explanation = {}
        for model, cols in (("edge", EDGE), ("board", GEOMETRY)):
            pred = np.zeros(len(test_pool))
            for seed in sorted({r["seed"] for r in test_pool}):
                i = np.array([r["seed"] != seed for r in train_pool])
                j = np.array([r["seed"] == seed for r in test_pool])
                weights = seed_weights(
                    [r for r, keep in zip(train_pool, i, strict=True) if keep]
                )
                pred[j] = fit(
                    train_base[i][:, cols], y_train[i], weights, test_base[j][:, cols]
                )
            explanation[model] = performance(
                test_pool, y_test, pred, np.arange(len(y_test))
            )
        results[label] = explanation
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.manifest:
        previous = json.loads(args.manifest.read_text())
        paths = [HERE / file for file in previous["sources"]]
    else:
        paths = sorted(p for p in HERE.glob("*.json") if p.name.startswith(PREFIXES))
    roots, sources, stats, rejects, rules = load_sources(paths)
    if args.manifest and previous["sources"] != sources:
        parser.error("Source hashes or replay counts changed since the saved survey")
    results = {}
    for horizon in HORIZONS:
        panes = {}
        for label, timely, family in (
            ("timely", True, None),
            ("hybrid_only", True, "hybrid"),
            ("mcts_only", True, "mcts"),
            ("non_deadline_control", False, None),
        ):
            data, repeats = make_pairs(roots, horizon, rules[0], timely, family)
            panes[label] = {
                "duplicate_occurrences": repeats,
                "pairs": data,
                **assess(data, (0, 2, 3) if label == "timely" else (3,)),
            }
        panes["family_transfer"] = cross_family(
            panes["hybrid_only"]["pairs"], panes["mcts_only"]["pairs"]
        )
        results[horizon] = panes
    output = {
        "features": FEATURES,
        "sources": sources,
        "replay_summary": dict(stats),
        "replay_rejections": rejects,
        "horizons": results,
    }
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
