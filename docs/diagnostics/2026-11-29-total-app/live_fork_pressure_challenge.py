"""Repeat censored primary pressure pairs in reverse arm order."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import live_fork_pressure as pressure


def challenge_plan(plan_path, source):
    original = pressure.read_plan(plan_path)
    result = json.loads(source.read_bytes())
    if (
        result["plan_sha256"] != pressure.digest(plan_path)
        or any(result[k] != v for k, v in original.items())
        or any(
            [g["seed"] for g in result[arm]] != original["seeds"]
            for arm in pressure.ARMS
        )
    ):
        raise ValueError("Repeat requires the completed registered primary panel")
    pairs = [
        (seed, order[::-1])
        for i, (seed, order) in enumerate(
            zip(original["seeds"], original["order"], strict=True)
        )
        if any(result[arm][i]["censored"] for arm in pressure.ARMS)
    ]
    if not 1 <= len(pairs) <= 2:
        raise ValueError("Reverse-order repeat requires one or two censored seed pairs")
    return {
        **original,
        "seeds": [seed for seed, _ in pairs],
        "order": [order for _, order in pairs],
        "challenge": "reversed_primary_censor",
        "primary_sha256": pressure.digest(source),
        "primary_plan_sha256": pressure.digest(plan_path),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode, fields in (
        ("plan", ("primary_plan", "primary", "challenge_plan")),
        ("run", ("primary_plan", "primary", "challenge_plan", "output")),
        ("verify", ("primary_plan", "primary", "challenge_plan", "input", "output")),
    ):
        p = sub.add_parser(mode)
        for field in fields:
            p.add_argument(field, type=Path)
    args = parser.parse_args()
    expected = challenge_plan(args.primary_plan, args.primary)
    if args.command == "plan":
        pressure.output(args.challenge_plan, expected)
        return

    def validate(path):
        registered = json.loads(path.read_bytes())
        if registered != expected:
            raise ValueError("Reverse-order run does not match the primary censor plan")
        return registered

    with patch.object(pressure, "read_plan", validate):
        if args.command == "run":
            pressure.live(args.challenge_plan, args.output)
        else:
            pressure.verify(args.challenge_plan, args.input, args.output)


if __name__ == "__main__":
    main()
