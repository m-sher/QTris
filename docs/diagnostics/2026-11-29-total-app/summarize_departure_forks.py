"""Summarize matched fourth-placement continuations from a verified ledger."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median, quantiles


ARMS = ("factual", "proposed")
SUPPORT = {
    (): "neither",
    ("factual",): "factual_only",
    ("proposed",): "proposed_only",
    ARMS: "both",
}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def matching(plan, raw, verified):
    for world, pair, played in zip(
        plan["worlds"], verified["pairs"], raw["rows"], strict=True
    ):
        root = plan["roots"][world["root"]]
        assert pair["seed"] == root["seed"] and pair["lock"] == root["lock"]
        assert (
            (world["root"], world["reveal"])
            == (pair["root"], pair["reveal"])
            == (played["root"], played["reveal"])
        )
        assert played["order"] == world["order"]
        for arm in ARMS:
            recorded = played["arms"][arm]
            audited = pair["arms"][arm]
            assert recorded["stop"] == audited["stop"]
            assert len(recorded["steps"]) == audited["locks"]
            assert max(recorded["times"]) == audited["max_ms"]
        yield root, world, pair, played


def payoff(end):
    return end["realized_attack"] + end["payable_bank"]


def paired_endpoint(rows, horizon):
    by_root, roots_by_seed = defaultdict(list), defaultdict(set)
    sums = {arm: Counter() for arm in ARMS}
    survival_disagreements = Counter({arm: 0 for arm in ARMS})
    root_sizes = Counter()
    resolved = 0
    for root, _, pair, _ in rows:
        index, seed = root["index"], root["seed"]
        root_sizes[index] += 1
        roots_by_seed[seed].add(index)
        ends = {arm: pair["arms"][arm]["endpoint"][str(horizon)] for arm in ARMS}
        for arm, end in ends.items():
            sums[arm]["unresolved"] += not end["resolved"]
        if not all(end["resolved"] for end in ends.values()):
            continue
        resolved += 1
        by_root[index].append(payoff(ends["proposed"]) - payoff(ends["factual"]))
        for arm, end in ends.items():
            sums[arm].update(
                survived=end["survival"],
                died=end["death"],
                played=end["locks"],
                realized=end["realized_attack"],
                payable_bank=end["payable_bank"],
            )
            peer = ends["proposed" if arm == "factual" else "factual"]
            survival_disagreements[arm] += end["survival"] and peer["death"]
    roots = {
        i: Fraction(sum(gains), len(gains))
        for i, gains in by_root.items()
        if len(gains) == root_sizes[i]
    }
    seeds = {
        seed: mean(roots[i] for i in indices)
        for seed, indices in roots_by_seed.items()
        if indices <= roots.keys()
    }
    seed_values = list(seeds.values())
    leave_one = [
        mean(seed_values[:i] + seed_values[i + 1 :])
        for i in range(len(seed_values))
        if len(seed_values) > 1
    ]
    return dict(
        resolved_pairs=resolved,
        censored_pairs=len(rows) - resolved,
        arms=sums,
        sole_survivor=survival_disagreements,
        gain=sum(gain for gains in by_root.values() for gain in gains),
        mean_complete_root_gain=str(mean(roots.values())) if roots else None,
        complete_root_gain={i: str(gain) for i, gain in roots.items()},
        mean_complete_seed_gain=str(mean(seed_values)) if seeds else None,
        complete_seed_gain={i: str(gain) for i, gain in seeds.items()},
        leave_one_seed_out=[str(min(leave_one)), str(max(leave_one))]
        if leave_one
        else None,
    )


def by_arm(rows, arm):
    timing, forced_first = [], []
    counts = Counter()
    stops = Counter()
    for root, world, pair, played in rows:
        row = pair["arms"][arm]
        counts.update(
            historical_keys=row["prefix"],
            continuation_keys=row["locks"],
            perfect_clears=row["perfect_clears"],
            breaks=row["breaks"],
            followed_certificates=row["followed"],
            offered_certificates=str(world["reveal"])
            in root["actions"][arm]["branches"],
        )
        stops[row["stop"]] += 1
        arms = played["arms"][arm]
        steps = arms["steps"]
        counts["perfect_clears_after_7"] += sum(
            bool(event["effect"][2]) and not any(event["board"]) for event in steps[7:]
        )
        route = steps[:7]
        if (
            len(route) == 7
            and not any(route[-1]["board"])
            and not any(event["broke"] or event["effect"][4] for event in route)
        ):
            counts["target_cycles_at_7"] += (
                root["sunk"]
                + sum(event["effect"][3] for event in route)
                + route[-1]["effect"][0]
                - arms["origin_bank"]
                >= 12
            )
        timing.extend(arms["times"])
        forced_first.append(arms["times"][0])
    return dict(
        counts=counts,
        stops=stops,
        all_timing_ms=timing_stats(timing),
        forced_first_ms=timing_stats(forced_first),
    )


def timing_stats(timing):
    return dict(
        attempts=len(timing),
        p50=median(timing),
        p95=quantiles(timing, n=20, method="inclusive")[-1]
        if len(timing) > 1
        else timing[0],
        max=max(timing),
        beyond_100ms=sum(ms > 100 for ms in timing),
    )


def summarize(plan, raw, verified):
    groups = defaultdict(list)
    for entry in matching(plan, raw, verified):
        root, world, _, _ = entry
        groups["all"].append(entry)
        matched = [
            arm
            for arm in ARMS
            if str(world["reveal"]) in root["actions"][arm]["branches"]
        ]
        groups[SUPPORT[tuple(matched)]].append(entry)
        if "common_typed_path" in root:
            group = "common_typed_path" if root["common_typed_path"] else "split_paths"
            groups[group].append(entry)
    return {
        name: dict(
            roots=len({root["index"] for root, *_ in rows}),
            seeds=len({root["seed"] for root, *_ in rows}),
            pairs=len(rows),
            by_arm={arm: by_arm(rows, arm) for arm in ARMS},
            endpoints={h: paired_endpoint(rows, h) for h in (24, 32, 48)},
        )
        for name, rows in groups.items()
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("plan", "played", "verified", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    plan, raw, verified = (
        json.loads(path.read_bytes())
        for path in (args.plan, args.played, args.verified)
    )
    plan_hash, played_hash = fingerprint(args.plan), fingerprint(args.played)
    assert verified["plan_sha256"] == raw["plan_sha256"] == plan_hash
    assert verified["raw_sha256"] == played_hash
    groups = summarize(plan, raw, verified)
    for h, totals in verified["aggregate"].items():
        endpoint = groups["all"]["endpoints"][int(h)]
        assert endpoint["gain"] == totals["gain"]
        assert endpoint["resolved_pairs"] == totals["pairs"]
    result = dict(
        plan_sha256=plan_hash,
        raw_sha256=played_hash,
        verified_sha256=fingerprint(args.verified),
        groups=groups,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
