"""Partition clean gameplay credit by the next return to an empty board."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import payable


def partition(games, horizon):
    result = defaultdict(lambda: dict(intervals=0, locks=0, generated=0, net_bank=0))
    for g in games:
        trace = g["trajectory"]
        assert len(trace) == horizon and not (
            g["own_death"] or g["censored"] or g["breaks"]
        )
        origin = attack = prior_bank = 0
        for i, event in enumerate(trace, 1):
            bank, _, _, sent, _ = event["effect"]
            attack += sent
            empty = not any(event["board"])
            if not empty and i < horizon:
                continue
            span = i - origin
            category = (
                "ten"
                if empty and span == 10
                else "other_return"
                if empty
                else "open_tail"
            )
            row = result[category]
            row["intervals"] += 1
            row["locks"] += span
            row["generated"] += attack
            row["net_bank"] += payable(bank) - prior_bank
            origin, prior_bank, attack = i, payable(bank), 0
    assert sum(r["locks"] for r in result.values()) == len(games) * horizon
    assert sum(r["generated"] for r in result.values()) == sum(
        g["realized_attack"] for g in games
    )
    assert sum(r["net_bank"] for r in result.values()) == sum(
        g["cashable_terminal_surge_potential"] for g in games
    )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    cohort = json.loads(raw)
    result = dict(
        source_sha256=sha256(raw).hexdigest(),
        arms={
            a: partition(cohort[a], cohort["cap"]) for a in ("selected", "paired_fit")
        },
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
