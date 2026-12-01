"""Confirm two ordinary-finisher accelerators on fresh indexed-wildcard games."""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
from gzip import decompress
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from burst_depth4_anytime_pilot import BurstDepth4Overlay, allocate
from live_burst_trial import PROFILE, denylist, frozen_paths, write
from live_finish_polish import CHECKPOINT, D, ROOT, digest, weights
from live_single_burst_union import compile_indexed
from live_terminal_finisher_trial import ORIGINAL, file_hashes
from qtris.survival import live_pc10

from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from retro_warm import load_library
from terminal_index_benchmark import install
from verify_live_fork_survival_panel import summarize_pairs, survival_status
from verify_search_discount import summarize

ARMS = ("archived", "guarded", "physical")
COUNT, CAP = 16, 512
DOMAIN = "qtris-terminal-finisher-3arm-confirm-heldout-v1"
INITIAL = D / "live_terminal_finisher512_08_plan.json"
EVIDENCE = D / "live_terminal_finisher512_08_verified.json"
PHYSICAL = D / "terminal_index_physical_panel16_verified.json"


def orders():
    forward = [ARMS[i:] + ARMS[:i] for i in range(3)]
    six_orders = forward + [x[::-1] for x in forward]
    return [list(six_orders[i % 6]) for i in range(COUNT)]


def seeds():
    return [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(COUNT)
    ]


def binary_assets(folder):
    paths = (
        "physical-layer/stream6.so",
        "physical-layer/compact2",
        "physical-layer/compactwords2",
        "physical6-b22.bin",
    )
    return {**file_hashes(folder), **{name: digest(folder / name) for name in paths}}


def inputs():
    base = json.loads(ORIGINAL.read_bytes())
    paths = frozen_paths("wildcard197", ROOT / base["cpu_receipt"])
    for p in (
        Path(__file__),
        ORIGINAL,
        INITIAL,
        EVIDENCE,
        PHYSICAL,
        D / "terminal_index_physical_panel.py",
        D / "live_terminal_finisher_trial.py",
        D / "fallback_finish.py",
        D / "pc_patterns/terminal_index_benchmark.py",
    ):
        paths[str(p.relative_to(ROOT))] = digest(p)
    return paths


def freeze(folder, out):
    first = json.loads(INITIAL.read_bytes())
    assert (
        weights(CHECKPOINT)
        == weights(ROOT / "checkpoints/latest")
        == first["fingerprints"]
    )
    known = json.loads(EVIDENCE.read_bytes())["arms"]
    assert all(
        known[name]["totals"]["locks"] == 4096 and not known[name]["totals"]["deaths"]
        for name in ARMS[:2]
    )
    proof = json.loads(PHYSICAL.read_bytes())["rows"]
    assert sum(r.get("generous_parity") is True for r in proof) == 22
    assert all(r["same"] or r.get("generous_parity") for r in proof)
    denied, old = denylist()
    old.update(first["seeds"])
    assert len(set(seeds())) == COUNT and not set(seeds()) & old
    plan = dict(
        domain=DOMAIN,
        profile=PROFILE,
        finisher_ms=8,
        arms=ARMS,
        cap=CAP,
        seeds=seeds(),
        order=orders(),
        fingerprint=first["fingerprints"],
        excluded_seeds=len(old),
        excluded=denied,
        inputs=inputs(),
        indexed_sha256=first["original"],
        archived_sha256=first["repair_sha256"],
        binary_assets=binary_assets(folder),
        stopping_rule="Every ordered arm runs from reset to lock512, death, or the original 100ms/no-action stop",
    )
    assert plan["binary_assets"]["guarded.so"] == first["terminal_index"]["guarded.so"]
    with out.open("x") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")


def validate(plan):
    assert (
        plan["domain"] == DOMAIN and plan["cap"] == CAP and plan["profile"] == PROFILE
    )
    assert (
        plan["seeds"] == seeds()
        and plan["order"] == orders()
        and tuple(plan["arms"]) == ARMS
    )
    assert plan["finisher_ms"] == 8 and plan["fingerprint"] == weights(CHECKPOINT)
    assert all(digest(D / p) == key for p, key in plan["excluded"].items())
    assert plan["inputs"] == inputs()


def run(plan, plan_sha, folder, cache, out):
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw

    validate(plan)
    assert plan["fingerprint"] == weights(ROOT / "checkpoints/latest")
    assert binary_assets(folder) == plan["binary_assets"]
    compact = folder / "physical-layer"
    libraries = dict(guarded=folder / "guarded.so", physical=compact / "stream6.so")
    tables = dict(
        guarded=install(libraries["guarded"], folder),
        physical=install(
            libraries["physical"], compact, 3, 22, folder / "physical6-b22.bin"
        ),
    )
    assert tables["physical"][3][1].shape == (4 + 2 * (1 << 22),)
    addresses = {a: t[3][1].ctypes.data for a, t in tables.items()}
    finish = {a: ColumnPC(path) for a, path in libraries.items()}
    indexed, _ = compile_indexed(cache)
    assert digest(indexed) == plan["indexed_sha256"]
    native = load_library(indexed)
    factory, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
    assert len(packed.book.nodes) == 218965
    result = dict(
        plan_sha256=plan_sha,
        arms=ARMS,
        cap=CAP,
        order=plan["order"],
        seeds=plan["seeds"],
        fingerprint=plan["fingerprint"],
        indexed=plan["indexed_sha256"],
        binary_assets=plan["binary_assets"],
        physical_table_words=tables["physical"][3][1].size,
        **{a: [] for a in ARMS},
    )
    with live_pc10.open_live_pc10(
        CHECKPOINT,
        cap=CAP,
        sims=PROFILE["sims"],
        leaves=PROFILE["leaves"],
        cpuct=PROFILE["cpuct"],
        search_budget_ms=PROFILE["fallback_ms"],
        planner=PROFILE["planner"],
        known_zero_garbage=True,
    ) as host:
        assert host.args.visible_survival_library and host.args.warm_credit_target == 12
        assert host.args.planner_ms == 82 and not host.args.polish_finish
        assert not hasattr(host.args, "finish_ms") or host.args.finish_ms == 8
        controllers = {
            a: factory(
                host.fallback,
                packed,
                native,
                copy(host.args),
                openings,
                finish_solver=finish.get(a),
            )
            for a in ARMS
        }
        assert all(
            x.repair is factory.keywords["repair"]
            and x.salvage_factory is factory.keywords["salvage_factory"]
            for x in controllers.values()
        )
        try:
            for seed, order in zip(plan["seeds"], plan["order"], strict=True):
                for arm in order:
                    player = controllers[arm]
                    trace = []
                    g = run_episode(
                        player, MatchedEnv(seed, PressureLaw(), CAP), CAP, True, trace
                    )
                    assert player.finish.solver is finish.get(arm, player.repair)
                    assert all(
                        t[3][1].ctypes.data == addresses[a] for a, t in tables.items()
                    )
                    g.update(seed=seed, trajectory=trace, book=player.report(trace))
                    player.close()
                    result[arm].append(g)
                    write(out, result)
                    print(
                        arm,
                        seed,
                        g["locks"],
                        g["stop_reason"],
                        g["realized_attack"],
                        g["cashable_terminal_surge_potential"],
                        flush=True,
                    )
        finally:
            for player in controllers.values():
                player.close()


def paired(a, b):
    outcomes = [survival_status(g, CAP) for g in (a, b)]
    credit = (
        None
        if "censored" in outcomes
        else b["realized_attack"]
        - a["realized_attack"]
        + b["cashable_terminal_surge_potential"]
        - a["cashable_terminal_surge_potential"]
    )
    first = next(
        (
            (i, *[e["decision_reason"] for e in (x, y)])
            for i, (x, y) in enumerate(zip(a["trajectory"], b["trajectory"]), 1)
            if any(x[k] != y[k] for k in ("board", "effect", "pieces_after"))
        ),
        None,
    )
    return dict(seed=a["seed"], outcomes=outcomes, gain=credit, first_difference=first)


def verify(plan, sha, trace, out):
    validate(plan)
    raw = trace.read_bytes()
    if trace.suffix == ".gz":
        raw = decompress(raw)
    data = json.loads(raw)
    assert data["plan_sha256"] == sha and data["indexed"] == plan["indexed_sha256"]
    assert all(
        data[k] == plan[k] for k in ("seeds", "order", "fingerprint", "binary_assets")
    )
    rules, env = shapes_and_kicks(), core()
    result = dict(
        raw_sha256=sha256(raw).hexdigest(), plan_sha256=sha, arms={}, comparisons={}
    )
    for label in ARMS:
        games = data[label]
        assert [g["seed"] for g in games] == plan["seeds"]
        for g in games:
            assert verify_keys(g, env, rules) == g["locks"]
            assert sum(ms > 100 for ms in g["timings"]) == g["misses"]
            assert all(ms <= 100 for ms in g["timings"][: g["locks"]])
        total = summarize(games)
        result["arms"][label] = dict(
            totals=total,
            max_ms=max(t for g in games for t in g["timings"]),
            finishes=sum(
                f["completed"] for g in games for f in g["book"]["fallback_finishes"]
            ),
            book_cycles=sum(g["book"]["completed"] for g in games),
            reasons=sum(
                (Counter(e["decision_reason"] for e in g["trajectory"]) for g in games),
                Counter(),
            ),
            stops=Counter(g["stop_reason"] for g in games),
        )
    for a, b in combinations(ARMS, 2):
        pairs = [
            paired(left, right) for left, right in zip(data[a], data[b], strict=True)
        ]
        result["comparisons"][f"{a}/{b}"] = dict(
            stats=summarize_pairs(pairs, CAP), pairs=pairs
        )
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    for mode, args in (
        ("freeze", ("folder", "output")),
        ("run", ("plan", "folder", "cache", "output")),
        ("verify", ("plan", "trace", "output")),
    ):
        q = commands.add_parser(mode)
        for arg in args:
            q.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.mode == "freeze":
        return freeze(args.folder, args.output)
    raw = args.plan.read_bytes()
    plan, stamp = json.loads(raw), sha256(raw).hexdigest()
    if args.mode == "run":
        return run(plan, stamp, args.folder, args.cache, args.output)
    return verify(plan, stamp, args.trace, args.output)


if __name__ == "__main__":
    main()
