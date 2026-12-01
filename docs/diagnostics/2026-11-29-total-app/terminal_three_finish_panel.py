"""Compare two- and three-placement physical filters at public fallback roots."""

from argparse import ArgumentParser
from collections import Counter
from gzip import compress, decompress
import json
from pathlib import Path
import sys
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import terminal_index_finish_panel as prior
from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from terminal_index_benchmark import digest, install
from visible_survival_audit import core


ARMS = ("physical_two", "physical_three")
FIELDS = ("keys", "boards", "effects", "credit", "holds")


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("folder", "source", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--arm", default="guarded")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    with TemporaryDirectory() as isolated:
        measure(args, Path(isolated))


def measure(args, isolated):
    folder = args.folder
    base = folder / "stream6.so"
    clone = isolated / "stream6.so"
    copyfile(base, clone)
    libraries = [base, clone]
    stream = folder / "physical6-b22.bin"
    keep = [
        install(libraries[0], folder, 3, 22, stream, True),
        install(libraries[1], folder, 3, 22, physical=True),
    ]
    solvers = dict(zip(ARMS, map(ColumnPC, libraries), strict=True))
    game_set = json.loads(decompress(args.source.read_bytes()))
    games = game_set[args.arm]
    assert len(games) == len(set(g["seed"] for g in games))
    inputs = [
        stream,
        *[
            folder / n
            for n in ("physical2", "physicalwords2", "physical3", "physicalwords3")
        ],
    ]
    report = dict(
        source=digest(args.source),
        arm=args.arm,
        library=digest(libraries[0]),
        tables={x.name: digest(x) for x in inputs},
        games=[],
    )
    rules, env = shapes_and_kicks(), core()
    for game in games:
        assert game["locks"] == 512 and not any(
            game[k] for k in ("own_death", "censored", "breaks")
        )
        with patch.object(prior, "ARMS", ARMS):
            measured = prior.counts_at(game, rules, solvers)
        deltas = Counter()
        certificates = []
        for row in measured["rows"]:
            released = {k: v for k, v in row["answers"].items() if v["released"]}
            if not released:
                continue
            for a, claim in released.items():
                deltas[f"{a}/{row['category']}"] += 1
                assert claim["ms"] <= 8, (game["seed"], row["index"], a, claim["ms"])
            if len(released) == 2:
                assert all(released[ARMS[0]][k] == released[ARMS[1]][k] for k in FIELDS)
            first = next(iter(released.values()))
            proof = prior.prove_plan(game, row["index"], first, rules, env)
            certificates.append(
                dict(
                    index=row["index"],
                    category=row["category"],
                    timings={k: v["ms"] for k, v in released.items()},
                    keys=first["keys"],
                    ledger=proof,
                )
            )
        report["games"].append(
            dict(
                seed=game["seed"],
                eligible=measured["eligible"],
                released=deltas,
                certificates=certificates,
            )
        )
        print(game["seed"], deltas, flush=True)
    with args.output.open("xb") as f:
        f.write(compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))
    assert all(keep) and "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
