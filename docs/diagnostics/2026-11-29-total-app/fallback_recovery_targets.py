"""Test auxiliary recovery targets for the public attention fallback on CPU."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from board_prospect import bits_to_board, features
from pc_patterns.chain_audit import (
    FULL,
    assert_live,
    landing,
    payable,
    score,
    shapes_and_kicks,
)
from matched_fallback_forks import replay


HERE = Path(__file__).resolve().parent
SEAM_HORIZON = 30
CYCLE_LOCKS = 10
MIN_CREDIT = 12
BOOTSTRAP = 10_000
FORK_SOURCE = "public_finish_salvage_long512_08.json"
FIELD_NAMES = ("mature_seam", "paid_cycle", "paid_cycle_given_seam")


def read(filename):
    data = (HERE / filename).read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def groups(seeds):
    return [seeds == seed for seed in np.unique(seeds)]


def sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -35, 35)))


def fit(training, target, weights):
    mean = np.average(training, axis=0, weights=weights)
    scale = np.sqrt(np.average((training - mean) ** 2, axis=0, weights=weights))
    scale[scale < 1e-8] = 1
    x = np.column_stack((np.ones(len(training)), (training - mean) / scale))
    penalty = np.eye(x.shape[1]) * 0.025
    penalty[0, 0] = 0
    coef = np.zeros(x.shape[1])
    for _ in range(30):
        prob = sigmoid(x @ coef)
        residual = x.T @ (weights * (prob - target)) + penalty @ coef
        if np.max(np.abs(residual)) < 1e-10:
            break
        curvature = ((weights * prob * (1 - prob))[:, None] * x).T @ x
        coef -= np.linalg.solve(curvature + penalty, residual)
    else:
        raise RuntimeError("Logistic calibration did not converge")
    return mean, scale, coef


def forecast(rows, parameters):
    mean, scale, coef = parameters
    return sigmoid(coef[0] + (rows - mean) / scale @ coef[1:])


def calibration_metrics(actual, predictions, seed_masks):
    squared = (actual - predictions) ** 2
    brier = np.array([squared[g].mean() for g in seed_masks])
    aucs = []
    for mask in seed_masks:
        yes = predictions[mask & actual]
        no = predictions[mask & ~actual]
        if len(yes) and len(no):
            aucs.append(((yes[:, None] > no) + 0.5 * (yes[:, None] == no)).mean())
    return {
        "brier": float(brier.mean()),
        "brier_per_seed": brier.tolist(),
        "within_seed_auc": float(np.mean(aucs)),
        "auc_seeds": len(aucs),
        "mean_prediction": float(np.mean([predictions[g].mean() for g in seed_masks])),
    }


def examples(panel):
    if panel["deadline_ms"] != 100 or not panel["enforce_deadline"]:
        raise ValueError("Expected a timely zero-garbage panel")
    rules = shapes_and_kicks()
    rows = []
    for game in panel["episodes"]:
        if (
            game["own_death"]
            or game["breaks"]
            or game["censored"]
            or game["misses"]
            or game["locks"] != panel["cap"]
            or max(game["timings"]) > 100
        ):
            raise ValueError(
                "Expected every reference game to finish within its deadlines"
            )
        roots = replay(game, rules)
        empty = np.array([not any(action[0]) for _, action, _, _ in roots])
        attack = np.cumsum([0, *(action[5] for _, action, _, _ in roots)])
        last_empty = -1
        for i, (root, action, keys, reason) in enumerate(roots):
            _, before, hold, bank, _, known = root
            after, next_hold, next_bank, next_combo, lines, hit, consumed = action
            if (
                reason == "anytime_mcts"
                and bank >= 4
                and hold
                and any(before)
                and not empty[i]
                and i + SEAM_HORIZON + CYCLE_LOCKS < len(roots)
            ):
                upcoming = np.flatnonzero(empty[i + 1 : i + SEAM_HORIZON + 1])
                mature = bool(len(upcoming))
                paid = False
                if mature:
                    first = i + 1 + upcoming[0]
                    last = first + CYCLE_LOCKS
                    seam_bank = roots[first][1][2]
                    later_bank = roots[last][1][2]
                    assert seam_bank >= 4
                    earned = attack[last + 1] - attack[first + 1]
                    earned += payable(later_bank) - payable(seam_bank)
                    paid = bool(
                        earned >= MIN_CREDIT
                        and empty[last]
                        and not empty[first + 1 : last].any()
                    )
                # Candidate information ends at this action's known afterstate.
                # The entering preview disclosed by the lock is deliberately blanked.
                pieces = [known[consumed], next_hold, *known[consumed + 1 :], 0]
                assert len(pieces) == 7 and consumed == 1
                assert keys[0] != 1 or next_hold == known[0]
                rows.append(
                    (
                        game["seed"],
                        i + 1,
                        after,
                        pieces,
                        next_combo,
                        i - 1 - last_empty,
                        lines,
                        hit + payable(next_bank) - payable(bank),
                        mature,
                        paid,
                        first + 1 if mature else None,
                    )
                )
            if empty[i]:
                last_empty = i
    return rows


def pack(rows):
    seeds, _, boards, pieces, combo, age, lines, credit, mature, paid, _ = map(
        np.asarray, zip(*rows)
    )
    positions = features(bits_to_board(boards), pieces, combo)
    simple = np.column_stack(
        (positions[:, 0], np.log1p(age), lines, credit, positions[:, -5])
    )
    public_supply = (pieces[:, :6, None] == np.arange(1, 8)).reshape(len(rows), -1)
    geometry = np.column_stack((simple, positions[:, 1:], public_supply))
    return seeds, mature, paid, (simple, geometry)


def compare_forecasts(train, panels):
    outputs = {}
    rng = np.random.default_rng(994953)
    for target_index, name in enumerate(FIELD_NAMES):
        train_seeds, train_mature, train_paid, train_inputs = train
        mask = train_mature if target_index == 2 else np.ones(len(train_seeds), bool)
        target = (train_mature if target_index == 0 else train_paid)[mask]
        train_groups = groups(train_seeds[mask])
        weights = np.zeros(len(target))
        for group in train_groups:
            weights[group] = 1 / (len(train_groups) * group.sum())
        base = float(weights @ target)
        parameters = [fit(x[mask], target, weights) for x in train_inputs]
        outputs[name] = {
            "train_rows": len(target),
            "train_positives": int(target.sum()),
            "seed_balanced_train_fraction": base,
            "evaluation": {},
        }
        for panel_name, panel in panels.items():
            seeds, mature, paid, test_inputs = panel
            mask = mature if target_index == 2 else np.ones(len(seeds), bool)
            test_groups = groups(seeds[mask])
            actual = (mature if target_index == 0 else paid)[mask]
            predictions = [np.full(len(actual), base)]
            predictions.extend(
                forecast(x[mask], p)
                for x, p in zip(test_inputs, parameters, strict=True)
            )
            metrics = {
                key: calibration_metrics(actual, values, test_groups)
                for key, values in zip(
                    ("prevalence", "stock_age_credit", "public_geometry"),
                    predictions,
                    strict=True,
                )
            }
            delta = np.subtract(
                metrics["public_geometry"]["brier_per_seed"],
                metrics["stock_age_credit"]["brier_per_seed"],
            )
            boot = rng.choice(delta, (BOOTSTRAP, len(delta)), replace=True).mean(axis=1)
            metrics["geometry_minus_stock_brier_ci95"] = np.quantile(
                boot, (0.025, 0.975)
            ).tolist()
            metrics["rows"] = len(actual)
            metrics["positives"] = int(actual.sum())
            outputs[name]["evaluation"][panel_name] = metrics
    return outputs


def fork_actions(forks, games):
    rules = shapes_and_kicks()
    outcomes = {}
    for row in forks["rows"]:
        seed, lock, keys = row["seed"], row["lock"], tuple(row["keys"])
        if (seed, lock, keys) in outcomes:
            continue
        (_, board, hold, bank, combo, known), _, _, reason = games[seed][lock - 1]
        assert reason == "anytime_mcts"
        if not any(board):
            continue
        swap = keys[0] == 1
        piece = (hold or known[1]) if swap else known[0]
        descriptor, cells = landing(board, piece, keys[swap:], rules)
        placed = list(board)
        for y, x in cells:
            assert not placed[y] & (1 << x)
            placed[y] |= 1 << x
        partial = tuple(line for line in placed if line != FULL)
        lines = 40 - len(partial)
        after = (0,) * lines + partial
        (next_bank, next_combo, attack), _, _ = score(
            lines, descriptor[-1], not any(after), bank, combo
        )
        assert next_bank >= bank
        assert_live(after)
        outcomes[seed, lock, keys] = (
            after,
            known[0] if swap else hold,
            next_bank,
            next_combo,
            lines,
            attack,
            1 + int(swap and not hold),
        )
    return outcomes


def fork_observations(forks, actions, control, treatment, horizon, field):
    matched = defaultdict(dict)
    for row in forks["rows"]:
        if row["requested_horizon"] != horizon or row["died"] or row["breaks"]:
            continue
        assert row["locks"] == horizon
        value = row["pcs"] if field == "pcs" else row["attack"] + payable(row["bank"])
        if field == "adjusted_credit":
            value += 0.3 * row["occupied"]
        for arm in row["arms"]:
            key = (row["seed"], row["lock"], row["trial"])
            assert arm not in matched[key]
            move = (row["seed"], row["lock"], tuple(row["keys"]))
            matched[key][arm] = (value, actions[move])
    return {
        k: round(v[treatment][0] - v[control][0], 8)
        for k, v in matched.items()
        if control in v and treatment in v and v[control][1] != v[treatment][1]
    }


def test_repeatability(deltas, tails, *, alternate=None):
    by_root = defaultdict(dict)
    for (seed, lock, trial), value in deltas.items():
        by_root[seed, lock][trial] = value
    complete_roots = {
        k: v for k, v in by_root.items() if sorted(v) == list(range(tails))
    }
    crossfold = defaultdict(list)
    opposite_direction = 0
    decisive = 0
    half = tails // 2
    rows = []
    for (seed, lock), v in sorted(complete_roots.items()):
        train = np.array([v[i] for i in range(tails)])
        key = (seed, lock)
        if alternate is not None:
            if any((*key, i) not in alternate for i in range(tails)):
                continue
            train = np.array([alternate[*key, i] for i in range(tails)])
        test = np.array([v[i] for i in range(tails)])
        means = np.array((train[:half].mean(), train[half:].mean()))
        evaluated = np.array((test[:half].mean(), test[half:].mean()))
        signs = np.sign(means)
        # Estimate a policy that keeps the original on a tied label.
        gain = np.where(signs > 0, evaluated[::-1], 0).mean()
        crossfold[seed].append([float(gain), float(test.mean())])
        decisive += int(np.count_nonzero(signs * np.sign(evaluated[::-1])))
        opposite_direction += int(
            np.count_nonzero(signs * np.sign(evaluated[::-1]) < 0)
        )
        rows.append(
            dict(
                seed=seed,
                lock=lock,
                label_halves=means.tolist(),
                test_halves=evaluated.tolist(),
            )
        )
    by_seed = np.asarray([np.mean(v, axis=0) for v in crossfold.values()])
    if not len(by_seed):
        raise ValueError("No paired roots remained after horizon censoring")
    rng = np.random.default_rng(38788)
    index = rng.integers(0, len(by_seed), size=(BOOTSTRAP, len(by_seed)))
    return dict(
        complete_roots=len(rows),
        seeds=len(by_seed),
        decisive_half_predictions=decisive,
        sign_accuracy=1 - opposite_direction / decisive if decisive else None,
        selected_over_control=float(by_seed[:, 0].mean()),
        selected_over_control_ci95=np.quantile(
            by_seed[index, 0].mean(axis=1), (0.025, 0.975)
        ).tolist(),
        always_treatment_over_control=float(by_seed[:, 1].mean()),
        always_treatment_over_control_ci95=np.quantile(
            by_seed[index, 1].mean(axis=1), (0.025, 0.975)
        ).tolist(),
        selected_over_always_treatment=float((by_seed[:, 0] - by_seed[:, 1]).mean()),
        selected_over_always_treatment_ci95=np.quantile(
            (by_seed[index, 0] - by_seed[index, 1]).mean(axis=1), (0.025, 0.975)
        ).tolist(),
        roots=rows,
    )


def compare_forks(forks, actions, control, treatment, *, horizon):
    def measure(end, field):
        return fork_observations(forks, actions, control, treatment, end, field)

    pcs = measure(horizon, "pcs")
    credit = measure(horizon, "adjusted_credit")
    early_pcs = measure(8, "pcs")
    early_credit = measure(8, "adjusted_credit")
    late_pcs = {k: pcs[k] - early_pcs[k] for k in pcs}
    prefix = 32 if horizon == 96 else 8
    prefixed = measure(prefix, "adjusted_credit")
    late_credit = {k: round(credit[k] - prefixed[k], 8) for k in credit}
    tails = forks["tails"]
    terminal_rows = [
        r for r in forks["rows"] if r["died"] or r["requested_horizon"] == horizon
    ]
    return {
        "horizon": horizon,
        "tails": tails,
        "credit_prefix_locks": prefix,
        "deaths_by_arm": [
            sum(r["died"] and arm in r["arms"] for r in terminal_rows)
            for arm in (control, treatment)
        ],
        "matched_surviving_tails": len(credit),
        "tails_with_different_PC_counts": sum(v != 0 for v in pcs.values()),
        "PC_count": test_repeatability(pcs, tails),
        "stock_adjusted": test_repeatability(credit, tails),
        "PC_9_to_end": test_repeatability(late_pcs, tails),
        "credit_after_early_window": test_repeatability(late_credit, tails),
        "late_credit_predicts_total_credit": test_repeatability(
            credit, tails, alternate=late_credit
        ),
        "early_credit_predicts_late_credit": test_repeatability(
            late_credit, tails, alternate=early_credit
        ),
        "late_PCs_predict_late_credit": test_repeatability(
            late_credit, tails, alternate=late_pcs
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panels, result_rows, hashes = {}, {}, {}
    profile = None
    for name in ("long512_08", "dev08", "rep08"):
        filename = f"public_finish_retile_closed2649_{name}.json"
        panel, hashes[filename] = read(filename)
        reference = {
            k: panel[k]
            for k in (
                "checkpoint_sha256",
                "book_sha256",
                "overlay_sha256",
                "boundary_overlay_sha256",
                "opening_table_sha256",
                "library_sha256",
                "repair_library_sha256",
                "salvage_library_sha256",
                "worlds",
                "sims",
                "leaves",
                "total_attack_credit",
                "planner_ms",
                "fallback_ms",
                "decision_ms",
            )
        }
        if profile is None:
            profile = reference
        assert reference == profile
        result_rows[name] = examples(panel)
        panels[name] = pack(result_rows[name])
    train = panels.pop("long512_08")
    prefix_train = pack(
        [
            row
            for row in result_rows["long512_08"]
            if row[1] + SEAM_HORIZON + CYCLE_LOCKS <= 192
        ]
    )
    assert sum(len(np.unique(p[0])) for p in (train, *panels.values())) == 24
    assert len(set(np.concatenate([p[0] for p in (train, *panels.values())]))) == 24
    panels["pooled16"] = tuple(
        np.concatenate((a, b))
        if not isinstance(a, tuple)
        else tuple(np.concatenate((x, y)) for x, y in zip(a, b, strict=True))
        for a, b in zip(panels["dev08"], panels["rep08"], strict=True)
    )
    old_long, hashes[FORK_SOURCE] = read(FORK_SOURCE)
    assert old_long["checkpoint_sha256"] == profile["checkpoint_sha256"]
    rules = shapes_and_kicks()
    fork_games = {game["seed"]: replay(game, rules) for game in old_long["episodes"]}
    forks = {}
    for filename, comparisons in (
        (
            "fallback_search_forks_long640_01.json",
            ((0, 1, "search_vs_prior"), (1, 2, "640_vs_ordinary")),
        ),
        (
            "fallback_eight_world_forks_h96_01.json",
            ((0, 1, "eight_worlds_vs_ordinary"),),
        ),
    ):
        source, hashes[filename] = read(filename)
        assert source["source_sha256"] == hashes[FORK_SOURCE]
        actions = fork_actions(source, fork_games)
        source["rows"] = [
            r
            for r in source["rows"]
            if (r["seed"], r["lock"], tuple(r["keys"])) in actions
        ]
        for control, treatment, name in comparisons:
            forks[name] = compare_forks(
                source, actions, control, treatment, horizon=source["horizon"]
            )
    report = {
        "source_sha256": hashes,
        "factual_profile": profile,
        "seam_horizon": SEAM_HORIZON,
        "cycle_locks": CYCLE_LOCKS,
        "min_credit": MIN_CREDIT,
        "forecast_train_seeds": np.unique(train[0]).tolist(),
        "forecast_eval_seeds": {
            name: np.unique(p[0]).tolist() for name, p in panels.items()
        },
        "forecast_distinct_seams": {
            name: {
                "first_seams": len(
                    {(row[0], row[-1]) for row in rows if row[-1] is not None}
                ),
                "first_seams_followed_by_paid_cycle": len(
                    {(row[0], row[-1]) for row in rows if row[-2]}
                ),
            }
            for name, rows in result_rows.items()
        },
        "forecast": compare_forecasts(train, panels),
        "forecast_train_prefix_192": compare_forecasts(prefix_train, panels),
        "forks": forks,
    }
    with args.output.open("x") as file:
        json.dump(report, file, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
