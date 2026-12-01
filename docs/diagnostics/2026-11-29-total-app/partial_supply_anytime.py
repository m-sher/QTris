"""Measure timed public continuations with precomputed partial-supply masks."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile
from subprocess import run

from burst_depth4_anytime_pilot import (
    SOURCE,
    BurstDepth4Overlay,
    allocate,
    cases,
    cpu_metadata,
    digest,
    plan_path,
)
from chain_audit import shapes_and_kicks
from qtris.survival.live_pc10 import native_library
from retro_warm import load_library
from terminal_tsd_pc2_public import P
from verify_burst_depth4_indexed import compile_indexed
from visible_survival_audit import core


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    indexed, sources = compile_indexed(args.cache)
    folder = args.cache / "partial"
    folder.mkdir(exist_ok=True)
    main, header = (folder / f"retro_bellman_{n}.cpp" for n in ("anytime", "native_v2"))
    for path in (main, header):
        copyfile(args.cache / "indexed" / path.name, path)
    patch = P / "retro_partial_supply_index.patch"
    run(["patch", "--batch", str(header), str(patch)], capture_output=True, check=True)
    partial = native_library(main, args.cache / "native", headers=(header,))
    libraries = {
        name: load_library(path)
        for name, path in (("indexed", indexed), ("partial", partial))
    }
    with cpu_metadata():
        factory, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
    rules, env = shapes_and_kicks(), core()
    result = dict(
        indexed_sources=sources,
        patch=digest(patch),
        cohort=digest(SOURCE),
        binaries={a: digest(Path(lib._name)) for a, lib in libraries.items()},
        samples=[],
    )
    for j, (game, i, raw, context, scope) in enumerate(
        cases(json.loads(SOURCE.read_bytes()))
    ):
        order = list(libraries)
        if j % 2:
            order.reverse()
        arms = {
            arm: plan_path(
                factory,
                packed,
                libraries[arm],
                openings,
                game,
                i,
                raw,
                context,
                rules,
                env,
            )
            for arm in order
        }
        result["samples"].append(
            dict(seed=game["seed"], lock=i + 1, scope=scope, order=order, arms=arms)
        )
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(args.output)
        print(
            j + 1,
            [(a, round(r["moves"][0]["ms"], 2), r["credit"]) for a, r in arms.items()],
            flush=True,
        )


if __name__ == "__main__":
    main()
