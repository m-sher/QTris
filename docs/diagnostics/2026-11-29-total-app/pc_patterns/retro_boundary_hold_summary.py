"""Summarize matched held-piece effects and seed-disjoint hold predictions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from retro_boundary_retile import digest
from retro_boundary_hold_value import BASELINE_RATE, ENDPOINTS, preceding_credit

METRICS = ("generated", "bank", "credit", "stock_adjusted", "pcs")


def estimate(samples):
    if not samples:
        return None
    clusters = sorted(samples)
    sums = np.array([np.sum(samples[s], axis=0) for s in clusters])
    counts = np.array([len(samples[s]) for s in clusters])
    rng = np.random.default_rng(88171)
    draws = rng.integers(len(sums), size=(20_000, len(sums)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return np.column_stack(
        (
            sums.sum(axis=0) / counts.sum(),
            np.quantile(estimates, (0.025, 0.975), axis=0).T,
        )
    ).tolist()


def h10(hold):
    return hold["target_suffixes"] / hold["total_future_suffixes"]


def utility(hold):
    return (hold["attempted_credit"] - BASELINE_RATE * hold["attempted_locks"]) / hold[
        "total_future_suffixes"
    ]


def prior_delta(root, held):
    return (
        preceding_credit(root, held) - root["selected_counter_matched_reference_credit"]
    )


def labels(root, held):
    obs = root["public"][2]
    current, baseline = root["holds"][str(held)], root["holds"][str(obs)]
    return [h10(current) - h10(baseline), utility(current) - utility(baseline)]


def earlier_candidates(root):
    return [
        int(h)
        for h, row in root["holds"].items()
        if row["status"] in ("same_counters", "observed")
    ]


def strongest_next(root, metric, equal_credit):
    actual = root["public"][2]
    options = (
        held
        for held in earlier_candidates(root)
        if not equal_credit or prior_delta(root, held) == 0
    )
    return max(
        options,
        key=lambda held: (
            metric(root["holds"][str(held)]),
            held == actual,
            -held,
        ),
    )


def features(root, held):
    shown, remaining = root["public"][:2]
    one = np.eye(7)[held - 1]
    phase = remaining.bit_count()
    crossing = np.eye(7)[phase]
    extra = [
        shown.count(held),
        int(shown[0] == held),
        int(bool(remaining & (1 << (held - 1)))),
        (shown.index(held) if held in shown else 6) / 6,
    ]
    return np.r_[one, np.outer(one, crossing).ravel(), extra]


def cross_fit(roots):
    held_types = list(range(1, 8))
    chosen = []
    for seed in sorted({r["seed"] for r in roots}):
        fit = [r for r in roots if r["seed"] != seed]
        measured = np.array(
            [[utility(r["holds"][str(h)]) for h in held_types] for r in fit]
        )
        centered = measured - measured.mean(axis=1, keepdims=True)
        mean_by_hold = centered.mean(axis=0)
        design = np.array([features(root, held) for root in fit for held in held_types])
        weights = np.linalg.solve(
            design.T @ design + np.eye(design.shape[1]) * 8, design.T @ centered.ravel()
        )
        for root in roots:
            if root["seed"] != seed:
                continue
            actual = root["public"][2]
            options = earlier_candidates(root)
            type_only = max(
                options,
                key=lambda h: (
                    mean_by_hold[h - 1] + prior_delta(root, h),
                    h == actual,
                    -h,
                ),
            )
            conditional = max(
                options,
                key=lambda h: (
                    features(root, h) @ weights + prior_delta(root, h),
                    h == actual,
                    -h,
                ),
            )
            chosen.append(
                {"root": root, "type_only": type_only, "conditional": conditional}
            )
    return chosen


def forecast_effect(roots, arm):
    groups, changed_groups = defaultdict(list), defaultdict(list)
    cost, upward, downward, changed = [], 0, 0, 0
    for root, held in roots:
        ds = labels(root, held)
        if arm != "synthetic":
            before = prior_delta(root, held)
            cost.append(before)
            ds += [before + ds[1]]
        groups[root["seed"]].append(ds)
        if held != root["public"][2]:
            changed += 1
            changed_groups[root["seed"]].append(ds)
            upward += int(ds[0] > 0)
            downward += int(ds[0] < 0)
    return {
        "names": [
            "target12_probability",
            "one_cycle_utility",
            *([] if arm == "synthetic" else ["utility_plus_preceding"]),
        ],
        "changed_roots": changed,
        "target_improved": upward,
        "target_lowered": downward,
        "all": estimate(groups),
        "changed": estimate(changed_groups),
        "preceding_delta_mean": float(np.mean(cost)) if cost else None,
        "preceding_delta_histogram": dict(Counter(cost)),
    }


def observed_effect(forecasts, rolls, arm, h):
    all_roots, changed_arms = defaultdict(list), defaultdict(list)
    wins = ties = losses = missing = altered = 0
    for x in rolls:
        root = forecasts[x["seed"], x["lock"]]
        old, new = x["held_by_arm"]["observed"], x["held_by_arm"][arm]
        changed = old != new
        altered += int(changed)
        for pair in x["trials"]:
            a, b = (
                pair["by_hold"][str(held)]["ends"].get(str(h)) for held in (new, old)
            )
            if not a or not b:
                missing += 1
                continue
            gen = a["generated"] - b["generated"]
            bank = a["net_bank"] - b["net_bank"]
            raw = gen + bank
            adj = raw + 0.3 * (a["ending_cells"] - b["ending_cells"])
            pcs = a["pcs"] - b["pcs"]
            difference = [gen, bank, raw, adj, pcs]
            if arm != "synthetic":
                difference += [
                    raw + prior_delta(root, new),
                    adj + prior_delta(root, new),
                ]
            wins += int(adj > 0)
            ties += int(adj == 0)
            losses += int(adj < 0)
            all_roots[x["seed"]].append(difference)
            if changed:
                changed_arms[x["seed"]].append(difference)
    return {
        "metrics": [
            *METRICS,
            *(
                []
                if arm == "synthetic"
                else ["credit_plus_preceding", "stock_adjusted_plus_preceding"]
            ),
        ],
        "all": estimate(all_roots),
        "changed": estimate(changed_arms),
        "altered_roots": altered,
        "matched": wins + ties + losses,
        "missing": missing,
        "stock_adjusted_wins_ties_losses": [wins, ties, losses],
    }


def summarize(prepared, rollouts):
    roots = prepared["rows"]
    by_root = {(r["seed"], r["lock"]): r for r in roots}
    conditional = cross_fit(roots)
    arms = {
        "exact_one_cycle": [(r, r["chosen_physical"]) for r in roots],
        "next_target_upper": [(r, strongest_next(r, h10, False)) for r in roots],
        "equal_prior_next_target_upper": [
            (r, strongest_next(r, h10, True)) for r in roots
        ],
        "next_utility_upper": [(r, strongest_next(r, utility, False)) for r in roots],
        "equal_prior_next_utility_upper": [
            (r, strongest_next(r, utility, True)) for r in roots
        ],
        "synthetic": [(r, r["chosen_synthetic"]) for r in roots],
        "type_only_cv": [(r["root"], r["type_only"]) for r in conditional],
        "conditional_cv": [(r["root"], r["conditional"]) for r in conditional],
        "extra_cycle": [
            (by_root[r["seed"], r["lock"]], r["held_by_arm"]["two_cycle"])
            for r in rollouts["rows"]
        ],
    }
    return {
        "roots": len(roots),
        "seeds": len({r["seed"] for r in roots}),
        "hold_classes": dict(
            Counter(h["status"] for root in roots for h in root["holds"].values())
        ),
        "roots_with_same_counter_alternative": sum(
            len(earlier_candidates(r)) > 1 for r in roots
        ),
        "hold_forecast_by_type": {
            str(held): float(np.mean([h10(r["holds"][str(held)]) for r in roots]))
            for held in range(1, 8)
        },
        "observed_hold_average_forecast": float(
            np.mean([h10(r["holds"][str(r["public"][2])]) for r in roots])
        ),
        "mean_within_root_spread": float(
            np.mean(
                [
                    max(h10(r) for r in x["holds"].values())
                    - min(h10(r) for r in x["holds"].values())
                    for x in roots
                ]
            )
        ),
        "forecast": {
            arm: forecast_effect(options, arm) for arm, options in arms.items()
        },
        "paired_rollouts": {
            arm: {
                h: observed_effect(by_root, rollouts["rows"], arm, h) for h in ENDPOINTS
            }
            for arm in ("reachable", "two_cycle", "synthetic")
        },
        "verified_locks": rollouts["verification_locks"],
        "fit_verified_locks": rollouts["fit_verification_locks"],
        "censored_trajectories": rollouts["censored_branches"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecasts", type=Path)
    p.add_argument("rollouts", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    f = json.loads(a.forecasts.read_bytes())
    r = json.loads(a.rollouts.read_bytes())
    if r["forecast_sha256"] != digest(a.forecasts):
        raise ValueError("Rollout roots differ from the exact forecasts")
    result = summarize(f, r)
    with a.out.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
