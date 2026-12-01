"""Run matched indexed-wildcard games with a guarded ordinary finisher."""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from burst_depth4_anytime_pilot import BurstDepth4Overlay, allocate
from live_burst_trial import PROFILE, denylist, frozen_paths, write
from live_finish_polish import CHECKPOINT, D, ROOT, digest, weights
from live_single_burst_union import compile_indexed
from qtris.survival import live_pc10

from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from retro_warm import load_library
from terminal_index_benchmark import install
from verify_live_fork_survival_panel import summarize_pairs, survival_status
from verify_search_discount import summarize

DOMAIN = "qtris-guarded-terminal-index-finisher-heldout-v1"
ARMS = ("archived", "guarded")
CAP = 512
COUNT = 8
ORIGINAL = D / "live_burst_wildcard197_512_08_plan.json"
ANCHOR = D / "public_finish_retile_closed2649_dev08.json"


def file_hashes(folder):
    names = (
        "control.so",
        "guarded.so",
        "compact2",
        "compact3",
        "compactwords2",
        "compactwords3",
    )
    return {name: digest(folder / name) for name in names}


def passes_parity(receipt):
    repaired = 0
    for r in receipt["rows"]:
        comparison = r.get("relaxed")
        if not comparison:
            assert r["same_timed"]
            continue
        a, b = (comparison[k] for k in ("control", "guarded"))
        assert a["released"] and b["released"]
        assert all(
            a[field] == b[field]
            for field in ("keys", "credit", "effects", "boards", "holds")
        )
        repaired += 1
    assert repaired
    return repaired


def run_hashes(prior, verdict):
    files = frozen_paths("wildcard197", ROOT / prior["cpu_receipt"])
    for extra in (
        Path(__file__),
        ORIGINAL,
        ANCHOR,
        verdict,
        D / "terminal_index_finish_panel.py",
        D / "fallback_finish.py",
    ):
        files[str(extra.relative_to(ROOT))] = digest(extra)
    return files


def freeze(folder, verdict, out):
    original = json.loads(ORIGINAL.read_bytes())
    assert original["candidate"] == "wildcard197" and original["profile"] == PROFILE
    assert (
        weights(CHECKPOINT)
        == weights(ROOT / "checkpoints/latest")
        == original["fingerprints"]
    )
    checked = json.loads(verdict.read_bytes())
    replicated = passes_parity(checked)
    denied, old = denylist()
    old.update(i["seed"] for i in checked["rows"])
    variations = [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(COUNT)
    ]
    assert not old & set(variations) and len(set(variations)) == COUNT
    plan = dict(
        domain=DOMAIN,
        seeds=variations,
        cap=CAP,
        order=[ARMS[i % 2 :] + ARMS[: i % 2] for i in range(COUNT)],
        original=original["indexed_sha256"],
        fingerprints=original["fingerprints"],
        repair_sha256=json.loads(ANCHOR.read_bytes())["repair_library_sha256"],
        finisher_ms=8,
        profile=PROFILE,
        denied=denied,
        distinct_excluded_seeds=len(old),
        evidence=str(verdict.relative_to(ROOT)),
        timed_disagreements_reconciled=replicated,
        inputs=run_hashes(original, verdict),
        terminal_index=file_hashes(folder),
    )
    with out.open("x") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")


def validate(plan):
    assert (
        plan["domain"] == DOMAIN and plan["profile"] == PROFILE and plan["cap"] == CAP
    )
    assert plan["fingerprints"] == weights(CHECKPOINT) and plan["finisher_ms"] == 8
    initial = json.loads(ORIGINAL.read_bytes())
    assert plan["original"] == initial["indexed_sha256"]
    assert plan["inputs"] == run_hashes(initial, ROOT / plan["evidence"])
    assert all(digest(D / name) == value for name, value in plan["denied"].items())
    assert plan["order"] == [list(ARMS[i % 2 :] + ARMS[: i % 2]) for i in range(COUNT)]


def run(plan, sha, folder, cache, out):
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw

    validate(plan)
    assert plan["fingerprints"] == weights(ROOT / "checkpoints/latest")
    assert plan["terminal_index"] == file_hashes(folder)
    layers = install(folder / "guarded.so", folder)
    guard = ColumnPC(folder / "guarded.so")
    binary, _ = compile_indexed(cache)
    assert digest(binary) == plan["original"]
    factory, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
    assert len(packed.book.nodes) == 218965
    native = load_library(binary)
    receipt = dict(
        plan_sha256=sha,
        cap=CAP,
        seeds=plan["seeds"],
        order=plan["order"],
        arms=ARMS,
        fingerprints=plan["fingerprints"],
        native=plan["original"],
        terminal_index=plan["terminal_index"],
        layers={d: len(a) for d, (a, _) in layers.items()},
        **{arm: [] for arm in ARMS},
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
        assert host.args.warm_credit_target == 12 and host.args.planner_ms == 82
        assert host.args.visible_survival_library and not host.args.polish_finish
        assert not hasattr(host.args, "finish_ms") or host.args.finish_ms == 8
        archived = factory(host.fallback, packed, native, copy(host.args), openings)
        guarded = factory(
            host.fallback,
            packed,
            native,
            copy(host.args),
            openings,
            finish_solver=guard,
        )
        actors = dict(archived=archived, guarded=guarded)
        assert archived.repair is guarded.repair is factory.keywords["repair"]
        assert (
            archived.salvage_factory
            is guarded.salvage_factory
            is factory.keywords["salvage_factory"]
        )
        try:
            for seed, order in zip(plan["seeds"], plan["order"], strict=True):
                for arm in order:
                    player = actors[arm]
                    trajectory = []
                    game = run_episode(
                        player,
                        MatchedEnv(seed, PressureLaw(), CAP),
                        CAP,
                        True,
                        trajectory,
                    )
                    assert player.finish.solver is (
                        guard if arm == "guarded" else archived.repair
                    )
                    game.update(
                        seed=seed, trajectory=trajectory, book=player.report(trajectory)
                    )
                    player.close()
                    receipt[arm].append(game)
                    write(out, receipt)
                    print(
                        arm,
                        seed,
                        game["locks"],
                        game["stop_reason"],
                        game["realized_attack"],
                        game["cashable_terminal_surge_potential"],
                        flush=True,
                    )
        finally:
            for player in actors.values():
                player.close()


def verify(plan, sha, trace, out):
    validate(plan)
    raw = trace.read_bytes()
    if trace.suffix == ".gz":
        raw = decompress(raw)
    data = json.loads(raw)
    assert data["plan_sha256"] == sha and data["native"] == plan["original"]
    assert all(
        data[k] == plan[k] for k in ("seeds", "order", "fingerprints", "terminal_index")
    )
    rules, env = shapes_and_kicks(), core()
    result = dict(
        raw_sha256=sha256(raw).hexdigest(), plan_sha256=sha, arms={}, pairs=[]
    )
    for label in ARMS:
        games = data[label]
        assert [g["seed"] for g in games] == plan["seeds"]
        for g in games:
            assert verify_keys(g, env, rules) == g["locks"]
            assert sum(ms > 100 for ms in g["timings"]) == g["misses"]
            assert all(ms <= 100 for ms in g["timings"][: g["locks"]])
        result["arms"][label] = dict(
            totals=summarize(games),
            max_ms=max(t for g in games for t in g["timings"]),
            finishes=sum(
                f["completed"] for g in games for f in g["book"]["fallback_finishes"]
            ),
            book_cycles=sum(g["book"]["completed"] for g in games),
            reasons=sum(
                (Counter(e["decision_reason"] for e in g["trajectory"]) for g in games),
                Counter(),
            ),
        )
    for a, b in zip(*(data[k] for k in ARMS), strict=True):
        outcomes = [survival_status(g, CAP) for g in (a, b)]
        gain = None
        if "censored" not in outcomes:
            gain = (
                b["realized_attack"]
                - a["realized_attack"]
                + b["cashable_terminal_surge_potential"]
                - a["cashable_terminal_surge_potential"]
            )
        first = next(
            (
                (i, [x["decision_reason"], y["decision_reason"]])
                for i, (x, y) in enumerate(zip(a["trajectory"], b["trajectory"]), 1)
                if any(x[k] != y[k] for k in ("board", "effect", "pieces_after"))
            ),
            None,
        )
        result["pairs"].append(
            dict(
                seed=a["seed"],
                outcomes=outcomes,
                gain=gain,
                first_difference=first,
                starts={
                    label: [
                        (f["start"], f["length"], f["credit"])
                        for f in g["book"]["fallback_finishes"]
                        if f["played"]
                    ]
                    for label, g in zip(ARMS, (a, b), strict=True)
                },
            )
        )
    result["paired"] = summarize_pairs(result["pairs"], CAP)
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    for name, arguments in (
        ("freeze", ("folder", "evidence", "output")),
        ("run", ("plan", "folder", "cache", "output")),
        ("verify", ("plan", "trace", "output")),
    ):
        q = commands.add_parser(name)
        for a in arguments:
            q.add_argument(a, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.mode == "freeze":
        return freeze(args.folder, args.evidence.resolve(), args.output)
    blob = args.plan.read_bytes()
    plan, digest_value = json.loads(blob), sha256(blob).hexdigest()
    if args.mode == "run":
        return run(plan, digest_value, args.folder, args.cache, args.output)
    return verify(plan, digest_value, args.trace, args.output)


if __name__ == "__main__":
    main()
