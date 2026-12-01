"""Freeze, execute and verify a matched clean burst-planner gameplay trial."""

from argparse import ArgumentParser
from copy import copy
from gzip import decompress
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from live_single_burst_union import (
    BURST,
    CATALOG,
    D,
    MIXED,
    NINTH,
    P,
    SINGLES,
    allocate_full,
    compile_indexed,
)
from burst_depth4_anytime_pilot import BurstDepth4Overlay, allocate
from live_finish_polish import CHECKPOINT, ROOT, digest, excluded, weights
from qtris.survival import live_pc10

from chain_audit import shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from retro_warm import load_library


DOMAIN = "qtris-combined-burst-indexed-heldout-v1"
ARMS = ("closed", "expanded")
CAP = 512
COUNT = 8
PROFILE = dict(
    planner="closed2649",
    pressure=0,
    target=12,
    sims=256,
    leaves=16,
    cpuct=1.5,
    fallback_ms=88,
    planner_ms=82,
    overall_ms=100,
)


def write(path, result):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    tmp.replace(path)


def frozen_paths(candidate, receipt):
    assets = [NINTH, BURST, CATALOG]
    if candidate == "full":
        assets.extend([MIXED, SINGLES])
    paths = [
        Path(__file__),
        receipt,
        D / "live_single_burst_union.py",
        D / "burst_depth4_anytime_pilot.py",
        D / "verify_burst_depth4_indexed.py",
        D / "live_tsd_union.py",
        D / "public_mcts_closed_book.py",
        ROOT / "src/qtris/survival/live_pc10.py",
        ROOT / "src/qtris/survival/public_mcts.py",
        ROOT / "src/qtris/survival/public_mcts_anytime.py",
        ROOT / "src/qtris/survival/game.py",
        P / "retro_capture192_book.json",
        P / "retro_closure_full01.json.gz",
        P / "retro_retile_closed2649_01.json.gz",
        P / "retro_public_reset5040_01.json.gz",
        P / "retro_utility_native.cpp",
        P / "retro_bellman_anytime.cpp",
        P / "retro_bellman_native_v2.cpp",
        P / "retro_indexed_inventory.patch",
        P / "single_burst_public.py",
        *assets,
    ]
    return {str(f.relative_to(ROOT)): digest(f) for f in paths}


def denylist():
    hashes, seen = excluded()
    for path in sorted(D.glob("*plan*.json")):
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict):
            continue
        entries = [
            s
            for key in ("seeds", "train_seeds", "validation_seeds")
            for s in data.get(key, ())
            if isinstance(s, int)
        ]
        if entries:
            hashes[path.name] = sha256(raw).hexdigest()
            seen.update(entries)
    for path in (BURST, CATALOG):
        from live_single_burst_union import asset

        seen.update(asset(path)["seeds"])
    return hashes, seen


def fresh(known):
    seeds = []
    i = 0
    while len(seeds) < COUNT:
        seed = int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        seed = seed % 2147483646 + 1
        if seed not in known and seed not in seeds:
            seeds.append(seed)
        i += 1
    return seeds


def freeze(candidate, receipt, out):
    data = json.loads(receipt.read_bytes())
    assert weights(CHECKPOINT) == weights(ROOT / "checkpoints/latest")
    if candidate == "full":
        paths = [s["arms"]["full_indexed"] for s in data["samples"]]
        assert len(paths) == len(data["parity"]) == 31
        assert all(m["moves"][0]["admitted"] for m in paths)
        assert all(turn["ms"] <= 100 for m in paths for turn in m["moves"])
    else:
        assert len(data["rows"]) == 31 and data["assets"][CATALOG.name] == digest(
            CATALOG
        )
        paths = [r["bounded"]["indexed"] for r in data["rows"]]
        assert all(m["moves"][0]["admitted"] for m in paths)
        assert all(turn["ms"] <= 100 for m in paths for turn in m["moves"])
    denied, known = denylist()
    seeds = fresh(known)
    report = dict(
        domain=DOMAIN,
        candidate=candidate,
        cap=CAP,
        seeds=seeds,
        order=[ARMS[i % 2 :] + ARMS[: i % 2] for i in range(COUNT)],
        excluded_seed_count=len(known),
        denied=denied,
        inputs=frozen_paths(candidate, receipt),
        cpu_receipt=str(receipt.relative_to(ROOT)),
        indexed_sha256=data["indexed_sha256"],
        checkpoint=str(CHECKPOINT.relative_to(ROOT)),
        fingerprints=weights(CHECKPOINT),
        profile=PROFILE,
    )
    with out.open("x") as dest:
        json.dump(report, dest, indent=2)
        dest.write("\n")
    print(candidate, seeds, report["indexed_sha256"], flush=True)


def validate(plan):
    assert plan["domain"] == DOMAIN and plan["cap"] == CAP
    assert len(set(plan["seeds"])) == COUNT
    assert plan["profile"] == PROFILE
    assert plan["order"] == [list(ARMS[i % 2 :] + ARMS[: i % 2]) for i in range(COUNT)]
    assert plan["inputs"] == frozen_paths(plan["candidate"], ROOT / plan["cpu_receipt"])
    assert plan["fingerprints"] == weights(ROOT / plan["checkpoint"])
    assert all(digest(D / name) == h for name, h in plan["denied"].items())


def run_trial(plan, plan_hash, cache, out):
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw

    validate(plan)
    assert plan["fingerprints"] == weights(ROOT / "checkpoints/latest")
    file, _ = compile_indexed(cache)
    assert digest(file) == plan["indexed_sha256"]
    if plan["candidate"] == "full":
        _, (factory, packed, _, openings) = allocate_full(verify_cpu=True)
    else:
        factory, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
    lib = load_library(file)
    result = dict(
        plan_sha256=plan_hash,
        candidate=plan["candidate"],
        cap=CAP,
        seeds=plan["seeds"],
        order=plan["order"],
        indexed_sha256=digest(file),
        checkpoint_fingerprints=plan["fingerprints"],
        closed=[],
        expanded=[],
    )
    with live_pc10.open_live_pc10(
        ROOT / plan["checkpoint"],
        cap=CAP,
        sims=PROFILE["sims"],
        leaves=PROFILE["leaves"],
        cpuct=PROFILE["cpuct"],
        search_budget_ms=PROFILE["fallback_ms"],
        planner=PROFILE["planner"],
        known_zero_garbage=True,
    ) as closed:
        assert closed.args.warm_credit_target == 12
        assert closed.args.planner_ms == 82 and closed.args.visible_survival_library
        expanded = factory(closed.fallback, packed, lib, copy(closed.args), openings)
        controllers = dict(closed=closed, expanded=expanded)
        try:
            for seed, order in zip(plan["seeds"], plan["order"], strict=True):
                for label in order:
                    actor = controllers[label]
                    trajectory = []
                    report = run_episode(
                        actor,
                        MatchedEnv(seed, PressureLaw(), CAP),
                        CAP,
                        True,
                        trajectory,
                    )
                    report.update(
                        seed=seed, trajectory=trajectory, book=actor.report(trajectory)
                    )
                    actor.close()
                    result[label].append(report)
                    write(out, result)
                    print(
                        label,
                        seed,
                        report["locks"],
                        report["stop_reason"],
                        report["realized_attack"],
                        report["cashable_terminal_surge_potential"],
                        flush=True,
                    )
        finally:
            expanded.close()


def verify_trial(plan, plan_hash, live, out):
    validate(plan)
    raw = live.read_bytes()
    if live.suffix == ".gz":
        raw = decompress(raw)
    report = json.loads(raw)
    assert report["plan_sha256"] == plan_hash
    assert report["indexed_sha256"] == plan["indexed_sha256"]
    assert report["checkpoint_fingerprints"] == plan["fingerprints"]
    assert report["candidate"] == plan["candidate"] and report["cap"] == plan["cap"]
    assert report["seeds"] == plan["seeds"] and report["order"] == plan["order"]
    rules, env = shapes_and_kicks(), core()
    result = dict(plan_sha256=plan_hash, live_sha256=sha256(raw).hexdigest(), arms={})
    for arm in ARMS:
        stats = []
        for seed, game in zip(plan["seeds"], report[arm], strict=True):
            assert seed == game["seed"]
            locks = verify_keys(game, env, rules)
            assert all(isfinite(ms) and ms >= 0 for ms in game["timings"])
            assert sum(ms > 100 for ms in game["timings"]) == game["misses"]
            assert all(ms <= 100 for ms in game["timings"][:locks])
            assert locks <= CAP and (
                locks == CAP or game["own_death"] or game["censored"]
            )
            stats.append(
                dict(
                    seed=seed,
                    locks=locks,
                    generated=game["realized_attack"],
                    payable=game["cashable_terminal_surge_potential"],
                    breaks=game["breaks"],
                    died=game["own_death"],
                    misses=game["misses"],
                    censored=game["censored"],
                    max_ms=max(game["timings"]),
                )
            )
        result["arms"][arm] = stats
    write(out, result)
    print("verified", sum(g["locks"] for x in result["arms"].values() for g in x))


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    prepare = commands.add_parser("freeze")
    prepare.add_argument("candidate", choices=("full", "wildcard197"))
    prepare.add_argument("receipt", type=Path)
    prepare.add_argument("output", type=Path)
    live = commands.add_parser("run")
    live.add_argument("plan", type=Path)
    live.add_argument("cache", type=Path)
    live.add_argument("output", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("plan", type=Path)
    verify.add_argument("input", type=Path)
    verify.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    if args.mode == "freeze":
        freeze(args.candidate, args.receipt.resolve(), args.output)
    else:
        raw = args.plan.read_bytes()
        plan, plan_hash = json.loads(raw), sha256(raw).hexdigest()
        if args.mode == "run":
            run_trial(plan, plan_hash, args.cache, args.output)
        else:
            verify_trial(plan, plan_hash, args.input, args.output)


if __name__ == "__main__":
    main()
