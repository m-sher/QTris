"""Measure bounded continuation quality and paired tail variation from saved worlds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ARMS = ("closed", "expanded")


def summarize(grade, data):
    first = {r["seed"]: r for r in grade["samples"] if r["scope"] == "first"}
    results, deltas = [], {0: Fraction(1)}
    assert len(first) == len(data["rows"]) == data["checked_first_moves"] == 16
    for row in data["rows"]:
        baseline = first[row["seed"]]
        assert row["lock"] == baseline["lock"]
        result = dict(seed=row["seed"], lock=row["lock"], arms={})
        left, right = (row["arms"][a]["worlds"] for a in ARMS)
        assert left.keys() == right.keys()
        sample_deltas = Counter(
            (right[w][0] == "target") - (left[w][0] == "target") for w in left
        )
        next_deltas = defaultdict(Fraction)
        for k, old in deltas.items():
            for d, count in sample_deltas.items():
                next_deltas[k + d] += old * Fraction(count, len(left))
        deltas = dict(next_deltas)
        for arm in ARMS:
            original = baseline["arms"][arm]
            checked = row["arms"][arm]
            world = checked["worlds"]
            states = Counter(v[0] for v in world.values())
            paid = Counter(v[1] for v in world.values() if v[0] in ("target", "low_pc"))
            assert len(world) == original["first"]["total_future_suffixes"]
            result["arms"][arm] = dict(
                forecast_mass=original["first"]["target_suffixes"],
                worlds=len(world),
                states=states,
                completed_credit_counts=paid,
                actual_tail=checked["worlds"][checked["factual_world"]],
                recorded_reached_12=original["reached_12"],
                continuation_deadline_worlds=sum(
                    bool(v[2] & 1) or v[0].endswith("deadline") for v in world.values()
                ),
                continuation_node_cap_worlds=sum(
                    bool(v[2] & 2) or v[0].endswith("nodes") for v in world.values()
                ),
                max_ms=checked["max_continuation_ms"],
                queried=checked["queried"],
                root_timed_same_key=checked["root_timed_same_key"],
            )
        results.append(result)
    panels = {}
    for arm in ARMS:
        rows = [r["arms"][arm] for r in results]
        wins = sum(r["actual_tail"][0] == "target" for r in rows)
        panels[arm] = dict(
            mean_forecast=mean(r["forecast_mass"] / r["worlds"] for r in rows),
            mean_bounded=mean(r["states"].get("target", 0) / r["worlds"] for r in rows),
            mean_bounded_13_plus=mean(
                sum(
                    n
                    for score, n in r["completed_credit_counts"].items()
                    if score >= 13
                )
                / r["worlds"]
                for r in rows
            ),
            mean_bounded_14_plus=mean(
                sum(
                    n
                    for score, n in r["completed_credit_counts"].items()
                    if score >= 14
                )
                / r["worlds"]
                for r in rows
            ),
            categories=sum((r["states"] for r in rows), Counter()),
            actual_tail_wins=wins,
            recorded_tail_wins=sum(r["recorded_reached_12"] for r in rows),
            sampled_tail_agreement=sum(
                (r["actual_tail"][0] == "target") == r["recorded_reached_12"]
                for r in rows
            ),
            continuation_deadline_worlds=sum(
                r["continuation_deadline_worlds"] for r in rows
            ),
            continuation_node_cap_worlds=sum(
                r["continuation_node_cap_worlds"] for r in rows
            ),
            max_continuation_ms=max(r["max_ms"] for r in rows),
            queried=sum(r["queried"] for r in rows),
            root_timed_same_key=sum(r["root_timed_same_key"] for r in rows),
        )
    observed = (
        panels["expanded"]["recorded_tail_wins"]
        - panels["closed"]["recorded_tail_wins"]
    )
    return dict(
        arms=panels,
        rows=results,
        observed_recorded_delta=observed,
        compatible_tape_delta_distribution={
            k: float(v) for k, v in sorted(deltas.items())
        },
        probability_of_delta_at_most_observed=float(
            sum(v for k, v in deltas.items() if k <= observed)
        ),
    )


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("pilot", "worlds", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    initial, expanded = args.pilot.read_bytes(), args.worlds.read_bytes()
    if args.worlds.suffix == ".gz":
        expanded = gzip.decompress(expanded)
    data = json.loads(expanded)
    assert sha256(initial).hexdigest() == data["timed_source"]
    record = summarize(json.loads(initial), data)
    record["worlds_sha256"] = sha256(expanded).hexdigest()
    with args.output.open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
