"""Combine disjoint mature-empty discovery tapes for the consecutive-clear study."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("panels", nargs="+", type=Path)
    args = parser.parse_args()
    panels = sorted(args.panels)
    inputs = {}
    games = []
    for panel in panels:
        raw = panel.read_bytes()
        inputs[panel.name] = sha256(raw).hexdigest()
        games.extend(json.loads(raw)["arms"]["episodes"])
    if len({g["seed"] for g in games}) != len(games):
        parser.error("Discovery panels share seeds")
    with args.output.open("x") as f:
        json.dump(
            dict(panels=inputs, arms={"episodes": games}), f, separators=(",", ":")
        )
        f.write("\n")


if __name__ == "__main__":
    main()
