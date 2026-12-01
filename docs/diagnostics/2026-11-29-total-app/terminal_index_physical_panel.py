"""Compare the compact physical terminal index at the same eight-millisecond gate."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import terminal_index_finish_panel as prior

from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from terminal_index_benchmark import digest, install
from visible_survival_audit import core

ARMS = ("guarded", "physical")


def measure(folder, output):
    physical = folder / "physical-layer"
    folded = folder / "physical6-b22.bin"
    loaded = (
        install(folder / "guarded.so", folder),
        install(physical / "stream6.so", physical, 3, 22, folded),
    )
    solvers = dict(
        guarded=ColumnPC(folder / "guarded.so"),
        physical=ColumnPC(physical / "stream6.so"),
    )
    for s in solvers.values():
        s.solve([0] * 39 + [1008], (1,), 1, 4, -1, locks=1, deadline=perf_counter() + 1)
    rules = shapes_and_kicks()
    result = dict(
        library_inputs={
            **prior.file_hashes(folder),
            **{
                "physical/" + p.name: digest(p)
                for p in (
                    physical / "stream6.so",
                    physical / "compact2",
                    physical / "compactwords2",
                    folded,
                )
            },
        },
        sources={tag: digest(v[0]) for tag, v in prior.SOURCES.items()},
        budget_ms=8,
        panels={},
    )
    with patch.object(prior, "ARMS", ARMS):
        for label, game in prior.corpus():
            row = prior.counts_at(game, rules, solvers)
            result["panels"].setdefault(label, []).append(row)
            temp = output.with_suffix(".partial")
            temp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
            temp.replace(output)
            print(
                label,
                row["seed"],
                {
                    k: sum(r["answers"][k]["released"] for r in row["rows"])
                    for k in ARMS
                },
                flush=True,
            )
    assert all(loaded) and "tensorflow" not in sys.modules


def verify(path, output, folder):
    data = json.loads(path.read_bytes())
    assert data["sources"] == {tag: digest(v[0]) for tag, v in prior.SOURCES.items()}
    env, rules = core(), shapes_and_kicks()
    arrays = install(folder / "guarded.so", folder)
    original = ColumnPC(folder / "guarded.so")
    truth = {(label, g["seed"]): g for label, g in prior.corpus()}
    result = dict(source=digest(path), rows=[])
    for label, games in data["panels"].items():
        for game in games:
            factual = truth[label, game["seed"]]
            for r in game["rows"]:
                answers = {name: a for name, a in r["answers"].items() if a["released"]}
                if not answers:
                    continue
                ledger = {
                    a: prior.prove_plan(factual, r["index"], b, rules, env)
                    for a, b in answers.items()
                }
                same = len(answers) == 2 and all(
                    answers[ARMS[0]][f] == answers[ARMS[1]][f]
                    for f in ("keys", "credit", "effects", "boards", "holds")
                )
                row = dict(
                    panel=label,
                    seed=game["seed"],
                    index=r["index"],
                    category=r["category"],
                    certificates=ledger,
                    same=same,
                )
                if "physical" in answers and not same:
                    index = r["index"]
                    bot, restored = prior.prepared(factual, index, prior.CAP, rules)
                    full = prior.timed(
                        original, bot.collect(restored.public()), index, 500
                    )
                    row["generous_guarded"] = full
                    if full["released"]:
                        prior.prove_plan(factual, index, full, rules, env)
                    fields = ("keys", "credit", "effects", "boards", "holds")
                    row["generous_parity"] = json.dumps(
                        [full.get(f) for f in fields]
                    ) == json.dumps([answers["physical"].get(f) for f in fields])
                result["rows"].append(row)
    with output.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")
    assert arrays and "tensorflow" not in sys.modules


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--folder", default=Path("build/pc10-research/reverse-terminal"), type=Path
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.verify:
        return verify(args.input, args.output, args.folder)
    return measure(args.input, args.output)


if __name__ == "__main__":
    main()
