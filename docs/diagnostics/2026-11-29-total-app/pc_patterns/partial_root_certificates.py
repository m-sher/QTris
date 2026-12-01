"""Find all-reveal fourth placements at partially supported ten-lock entries."""

from argparse import ArgumentParser
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from departure_seven_worlds import evaluate
from retro_reentry import load_rollout
from terminal_index_benchmark import install
from terminal_tsd_pc2_public import masks
from visible_survival_audit import core


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("source", "departures", "table_dir", "library", "stream", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--per-seed", type=int, default=2)
    p.add_argument("--ms", type=int, default=150)
    p.add_argument("--include-zero", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    raw = args.source.read_bytes()
    report = json.loads(args.departures.read_bytes())
    assert sha256(raw).hexdigest() == report["source"]
    source = json.loads(raw)
    loaded = install(args.library, args.table_dir, 3, 22, args.stream, True)
    assert set(loaded) == {1, 2, 3}
    solver, engine = ColumnPC(args.library), load_rollout()
    rules, env = shapes_and_kicks(), core()
    data = dict(
        source=report["source"],
        departures=sha256(args.departures.read_bytes()).hexdigest(),
        library=sha256(args.library.read_bytes()).hexdigest(),
        ms=args.ms,
        per_seed=args.per_seed,
        include_zero=args.include_zero,
        arms={},
    )
    for arm, games in report["arms"].items():
        collected = []
        for g, saved in zip(source[arm], games, strict=True):
            assert g["seed"] == saved["seed"]
            mask = tuple(masks(g["trajectory"]))
            roots = []
            for r in saved["roots"]:
                c = next((v for v in r["choices"] if v["depth"] == 3), None)
                if (
                    c is None
                    or Fraction(c["best"]) == 1
                    or (not args.include_zero and not Fraction(c["best"]))
                ):
                    continue
                i = r["lock"] - 1 + 3
                row = evaluate(g, r, mask[i], solver, engine, rules, env, args.ms)
                roots.append(dict(graph=c, physical=row))
                if args.per_seed and len(roots) >= args.per_seed:
                    break
            print(
                arm,
                g["seed"],
                [
                    (
                        v["physical"]["factual_wins"],
                        v["physical"]["best_wins"],
                        len(v["physical"]["draws"]),
                    )
                    for v in roots
                ],
                flush=True,
            )
            collected.append(dict(seed=g["seed"], roots=roots))
        data["arms"][arm] = collected
    with args.output.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(data, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )


if __name__ == "__main__":
    main()
