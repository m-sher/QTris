"""Audit a registered matched zero-garbage checkpoint confirmation panel."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

from verify_search_discount import (
    bootstrap,
    core,
    payable,
    shapes_and_kicks,
    summarize,
    verify_keys,
)

ARMS = ("selected", "paired_fit")


def digest(blob):
    return sha256(blob).hexdigest()


def verify_plan(plan, directory):
    domain, start, count = (plan[k] for k in ("domain", "offset", "count"))
    seeds = [
        int.from_bytes(sha256(f"{domain}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(start, start + count)
    ]
    if seeds != plan["seeds"] or len(set(seeds)) != count:
        raise ValueError("Registered seed derivation disagrees")
    excluded = set()
    for name, expected in plan["excluded_panel_sha256"].items():
        raw = (directory / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Excluded panel changed at {name}")
        panel = json.loads(raw)
        for field in ("seeds", "train_seeds", "validation_seeds"):
            excluded.update(panel.get(field, ()))
        excluded.update(root["seed"] for root in panel.get("roots", ()))
    if excluded.intersection(seeds) or len(excluded) != plan["excluded_unique_seeds"]:
        raise ValueError("A registered seed overlaps the exclusion panel")
    if (
        digest((directory / "fresh_fork_projection.py").read_bytes())
        != plan["runner_sha256"]
    ):
        raise ValueError("The runner differs from the registered source")
    return seeds


def survival_status(game, cap):
    won = game["locks"] == cap and not game["own_death"]
    if game["censored"] != (not won and not game["own_death"]):
        raise ValueError("Censor and death flags disagree")
    return "complete" if won else "death" if game["own_death"] else "censored"


def summarize_pairs(pairs, cap):
    outcome = Counter(tuple(pair["outcomes"]) for pair in pairs)
    selected_only = outcome["complete", "death"]
    fit_only = outcome["death", "complete"]
    discordant = selected_only + fit_only
    survival_p = 2 * sum(
        comb(discordant, i) for i in range(min(selected_only, fit_only) + 1)
    )
    gain = [pair["gain"] for pair in pairs if pair["gain"] is not None]
    both = [pair["gain"] for pair in pairs if pair["outcomes"] == ["complete"] * 2]

    def credits(values):
        locks = cap * len(values)
        return dict(
            pairs=len(values),
            delta_credit=sum(values),
            delta_scheduled_app=sum(values) / locks if values else None,
            paired_seed_95=bootstrap(values, locks) if values else None,
        )

    return dict(
        outcomes={"/".join(k): count for k, count in sorted(outcome.items())},
        resolved=credits(gain),
        jointly_completed=credits(both),
        censored_pairs=len(pairs) - len(gain),
        exact_survival_sign_p=min(1.0, survival_p / (2**discordant)),
        selected_only_complete=selected_only,
        fit_only_complete=fit_only,
    )


def match_pairs(games, cap):
    pairs = []
    for selected, fit in zip(*(games[a] for a in ARMS), strict=True):
        if selected["seed"] != fit["seed"]:
            raise ValueError("The two arms have different reset seeds")
        statuses = [survival_status(g, cap) for g in (selected, fit)]
        gain = None
        if "censored" not in statuses:
            generated = [g["realized_attack"] for g in (selected, fit)]
            bank = [g["cashable_terminal_surge_potential"] for g in (selected, fit)]
            gain = generated[1] - generated[0] + bank[1] - bank[0]
        pairs.append(dict(seed=selected["seed"], gain=gain, outcomes=statuses))
    return pairs


def verify(plan_path, source, through=None):
    plan_bytes, trace_bytes = plan_path.read_bytes(), source.read_bytes()
    plan, raw = map(json.loads, (plan_bytes, trace_bytes))
    seeds = verify_plan(plan, plan_path.parent)
    n = through or len(seeds)
    if (
        not 1 <= n <= len(seeds)
        or raw["seeds"] != seeds
        or raw["cap"] != plan["cap"]
        or raw["experiment"]["seed_offset"] != plan["offset"]
        or raw["experiment"]["order"] != plan["order"]
        or raw["fingerprints"] != plan["fingerprints"]
    ):
        raise ValueError("Raw panel and predeclared setup differ")
    for arm in ARMS:
        observed = [g["seed"] for g in raw[arm]]
        if observed[:n] != seeds[:n] or observed != seeds[: len(observed)]:
            raise ValueError("A required arm or ordered seed is missing")
    cap = raw["cap"]
    env, rules = core(), shapes_and_kicks()
    summary = {}
    for arm in ARMS:
        games = raw[arm][:n]
        max_ms = 0.0
        for game in games:
            locks = game["locks"]
            if not 0 <= locks <= cap or verify_keys(game, env, rules) != locks:
                raise ValueError(
                    "Controller receipt differs from independent key replay"
                )
            status = survival_status(game, cap)
            expected_payable = (
                None
                if status == "censored"
                else 0
                if status == "death"
                else payable(game["terminal_bank"])
            )
            timings = game["timings"]
            if (
                game["cashable_terminal_surge_potential"] != expected_payable
                or game["keys_ready_within_deadline"] != locks
                or len(timings) not in (locks, locks + 1)
                or game["misses"] != sum(t > 100 for t in timings)
                or any(t > 100 for t in timings[:locks])
            ):
                raise ValueError(
                    "Terminal bank or serialized decision ledger disagrees"
                )
            max_ms = max(max_ms, max(timings, default=0))
        summary[arm] = dict(
            **summarize(games),
            completed=sum(survival_status(g, cap) == "complete" for g in games),
            forfeited_bank=sum(
                payable(g["terminal_bank"]) for g in games if g["own_death"]
            ),
            max_decision_ms=max_ms,
        )
    pairs = match_pairs({arm: raw[arm][:n] for arm in ARMS}, cap)
    assert "tensorflow" not in sys.modules
    return dict(
        plan_sha256=digest(plan_bytes),
        source_sha256=digest(trace_bytes),
        seeds=seeds[:n],
        cap=cap,
        summary=summary,
        confirmation_status="complete"
        if n == len(seeds) and not any(row["censored"] for row in summary.values())
        else "incomplete",
        comparison=summarize_pairs(pairs, cap),
        pairs=pairs,
    )


def pool(plan_path, source, earlier, confirmation):
    plan = json.loads(plan_path.read_bytes())
    expected = plan["excluded_panel_sha256"].get(earlier.name)
    previous_bytes, current_bytes = earlier.read_bytes(), source.read_bytes()
    previous, current = map(json.loads, (previous_bytes, current_bytes))
    cap = confirmation["cap"]
    if (
        digest(previous_bytes) != expected
        or digest(current_bytes) != confirmation["source_sha256"]
        or not set(previous["seeds"]).isdisjoint(current["seeds"])
        or previous["cap"] != cap
        or previous["fingerprints"] != plan["fingerprints"]
        or confirmation["seeds"] != current["seeds"]
    ):
        raise ValueError("Pool requires the registered independent matched trials")
    if len(previous["seeds"]) != 8:
        raise ValueError("Expected the original eight-seed panel")
    environment, rules = core(), shapes_and_kicks()
    for arm in ARMS:
        games = previous[arm]
        if [g["seed"] for g in games] != previous["seeds"]:
            raise ValueError("Original seed order disagrees")
        for g in games:
            if verify_keys(g, environment, rules) != g["locks"] or g["misses"]:
                raise ValueError("Historical key or deadline ledger disagrees")

    games = {a: previous[a] + current[a] for a in ARMS}
    pairs = match_pairs(games, cap)
    joint = {r["seed"] for r in pairs if r["outcomes"] == ["complete"] * 2}
    scopes = {
        "all": games,
        "jointly_completed": {
            arm: [g for g in games[arm] if g["seed"] in joint] for arm in ARMS
        },
    }
    totals = {}
    for scope, matches in scopes.items():
        totals[scope] = {}
        for arm, rows in matches.items():
            summary = summarize(rows)
            total_credit = summary["generated"] + summary["resolved_payable"]
            totals[scope][arm] = dict(
                **summary,
                completed=sum(survival_status(g, cap) == "complete" for g in rows),
                scheduled_app=total_credit / (cap * len(rows))
                if rows and not summary["censored"]
                else None,
            )
    return dict(
        source_sha256s=[expected, confirmation["source_sha256"]],
        totals=totals,
        comparison=summarize_pairs(pairs, cap),
        positive_pairs=sum(r["gain"] is not None and r["gain"] > 0 for r in pairs),
        negative_pairs=sum(r["gain"] is not None and r["gain"] < 0 for r in pairs),
        pairs=pairs,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--through", type=int)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    if args.through is not None and args.through < 1:
        parser.error("A progress check requires at least one paired seed")
    if args.through is not None and args.prior:
        parser.error("Pooling requires both complete recordings")
    result = verify(args.plan, args.source, args.through)
    if args.prior:
        result["pooled"] = pool(args.plan, args.source, args.prior, result)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
