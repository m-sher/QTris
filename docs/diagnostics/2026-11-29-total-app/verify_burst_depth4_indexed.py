"""Compare the indexed native kernel on the same broad burst graph and roots."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path
from shutil import copyfile
from subprocess import run
import sys
from time import perf_counter

from burst_depth4_anytime_pilot import (
    BURST,
    CATALOG,
    SOURCE,
    BurstDepth4Overlay,
    allocate,
    cases,
    cpu_metadata,
    digest,
    plan_path,
)
from qtris.survival.live_pc10 import native_library

from chain_audit import shapes_and_kicks
from retro_cold import NativePublic, compare_exact
from retro_warm import load_library
from terminal_tsd_pc2_public import P
from visible_survival_audit import core


def compile_indexed(cache):
    native = cache / "indexed"
    native.mkdir(parents=True, exist_ok=True)
    main, include = (
        native / f"retro_bellman_{n}.cpp" for n in ("anytime", "native_v2")
    )
    for p in (main, include):
        copyfile(P / p.name, p)
    patch = P / "retro_indexed_inventory.patch"
    run(["patch", "--batch", str(include), str(patch)], check=True, capture_output=True)
    compiled = native_library(main, cache / "native", headers=(include,))
    return compiled, {p.name: digest(p) for p in (main, include, patch)}


def pilot(cache, output):
    indexed_file, provenance = compile_indexed(cache)
    source = json.loads(SOURCE.read_bytes())
    graph = BurstDepth4Overlay()
    with cpu_metadata():
        factory, packed, ordinary, openings = allocate(graph, verify_cpu=True)
    assert len(packed.book.nodes) == 218965
    indexed = load_library(indexed_file)
    libraries = {"ordinary": ordinary, "indexed": indexed}
    rules, env = shapes_and_kicks(), core()
    result = dict(
        indexed_files=provenance,
        indexed_sha256=digest(indexed_file),
        ordinary_sha256=digest(Path(ordinary._name)),
        assets={p.name: digest(p) for p in (SOURCE, CATALOG, BURST)},
        rows=[],
    )

    with ExitStack() as stack:
        exact = {
            arm: stack.enter_context(NativePublic(lib, packed))
            for arm, lib in libraries.items()
        }
        for k, (g, i, raw, context, scope) in enumerate(cases(source)):
            row = dict(seed=g["seed"], lock=i + 1, scope=scope, parity={}, bounded={})
            for target in (12, 13, 14) if scope == "first" else (12,):
                tests = []
                for planner in exact.values():
                    action, grade = planner.decide(
                        packed.book.roots,
                        *context,
                        target,
                        nodes=16_000_000,
                        deadline=perf_counter() + 3,
                    )
                    tests.append((action, grade))
                (orig, proof), (alt, trial) = tests
                compare_exact(trial, proof)
                assert orig == alt
                row["parity"][target] = dict(
                    keys=list(orig.keys) if orig else None,
                    target=proof["target_suffixes"],
                    total=proof["total_future_suffixes"],
                )
            order = tuple(libraries)
            if k % 2:
                order = tuple(reversed(order))
            for arm in order:
                row["bounded"][arm] = plan_path(
                    factory,
                    packed,
                    libraries[arm],
                    openings,
                    g,
                    i,
                    raw,
                    context,
                    rules,
                    env,
                )
            result["rows"].append(row)
            tmp = output.with_suffix(".partial")
            tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
            tmp.replace(output)
            print(
                g["seed"],
                i + 1,
                scope,
                dict(
                    (
                        a,
                        (
                            r["moves"][0]["admitted"],
                            round(r["moves"][0]["ms"], 2),
                            r["credit"],
                        ),
                    )
                    for a, r in row["bounded"].items()
                ),
                flush=True,
            )
    assert "tensorflow" not in sys.modules


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    pilot(args.cache, args.output)


if __name__ == "__main__":
    main()
