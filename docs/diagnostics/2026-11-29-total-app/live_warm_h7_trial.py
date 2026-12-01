"""Freeze and run a paired guarded-wildcard trial with an optional warm H7 finish."""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from burst_depth4_anytime_pilot import BurstDepth4Overlay, allocate
from live_burst_trial import PROFILE, denylist, write
from live_finish_polish import CHECKPOINT, D, ROOT, digest, weights
from live_single_burst_union import compile_indexed
from live_terminal_finisher_confirm import INITIAL, paired
from qtris.survival import live_pc10
from warm_h7 import MAX_REPAIR_MS, h7_factory

from chain_audit import payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from retro_warm import load_library
from terminal_index_benchmark import install
from verify_live_fork_survival_panel import summarize_pairs
from verify_search_discount import summarize

DOMAIN = "qtris-guarded-warm-h7-heldout-v1"
ARMS = ("guarded", "guarded_h7")
CAP, COUNT = 512, 8
CONFIRM = D / "live_terminal_finisher512_16_plan.json"
CONFIRM_PROOF = D / "live_terminal_finisher512_16_verified.json"
H48 = D / "departure_universal_forks48_01.json"
H48_PROOF = D / "departure_universal_forks48_verified01.json"


def seeds():
    return [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(COUNT)
    ]


def rounds():
    return [list(ARMS if i % 2 == 0 else ARMS[::-1]) for i in range(COUNT)]


def asset_hashes(folder, wildcard):
    files = (
        "guarded.so",
        "compact2",
        "compact3",
        "compactwords2",
        "compactwords3",
        "physical2",
        "physicalwords2",
        "physical6-b22.bin",
    )
    return {
        **{name: digest(folder / name) for name in files},
        "wildcard": digest(wildcard),
    }


def sources(cpu):
    parent = json.loads(CONFIRM.read_bytes())
    paths = dict(parent["inputs"])
    files = (
        Path(__file__),
        D / "warm_h7.py",
        cpu,
        INITIAL,
        CONFIRM,
        CONFIRM_PROOF,
        H48,
        H48_PROOF,
    )
    paths.update({str(p.relative_to(ROOT)): digest(p) for p in files})
    return paths


def freeze(folder, wildcard, cpu, out):
    before = json.loads(CONFIRM.read_bytes())
    selected = json.loads(CONFIRM_PROOF.read_bytes())["arms"]["guarded"]["totals"]
    assert selected["locks"] == 16 * CAP and not any(
        selected[k] for k in ("censored", "deaths", "breaks", "misses")
    )
    evidence = json.loads(cpu.read_bytes())
    rows = [r for g in evidence["games"] for r in g["rows"]]
    accepted = [r for r in rows if r.get("worlds")]
    assert accepted and all(r["same"] for r in rows if not r.get("worlds"))
    assert any(r.get("timeout_checked") and r.get("expiry_checked") for r in rows)
    assets = asset_hashes(folder, wildcard)
    assert assets["guarded.so"] == before["binary_assets"]["guarded.so"]
    assert assets["wildcard"] == evidence["wild_sha256"]
    assert evidence["bellman_sha256"] == before["indexed_sha256"]
    assert (
        weights(CHECKPOINT)
        == weights(ROOT / "checkpoints/latest")
        == before["fingerprint"]
    )
    denied, seen = denylist()
    assert not set(seeds()) & seen and len(set(seeds())) == COUNT
    assert all(digest(ROOT / p) == checksum for p, checksum in before["inputs"].items())
    plan = dict(
        domain=DOMAIN,
        profile=PROFILE,
        finisher_ms=8,
        warm_repair_ms=MAX_REPAIR_MS,
        arms=ARMS,
        seeds=seeds(),
        order=rounds(),
        cap=CAP,
        excluded_seed_count=len(seen),
        denied=denied,
        fingerprint=before["fingerprint"],
        indexed=before["indexed_sha256"],
        assets=assets,
        sources=sources(cpu),
        cpu_receipt=str(cpu.relative_to(ROOT)),
        opportunities=len(accepted),
        rollout="Run every ordered arm from reset until 512 locks, death or the usual deadline stop",
    )
    with out.open("x") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")


def validate(plan):
    assert (
        plan["domain"] == DOMAIN and tuple(plan["arms"]) == ARMS and plan["cap"] == CAP
    )
    assert (
        plan["seeds"] == seeds()
        and plan["order"] == rounds()
        and plan["profile"] == PROFILE
    )
    assert plan["finisher_ms"] == 8 and plan["warm_repair_ms"] == MAX_REPAIR_MS
    assert plan["fingerprint"] == weights(CHECKPOINT)
    assert all(
        digest(ROOT / name) == checksum for name, checksum in plan["sources"].items()
    )
    assert all(
        digest(D / name) == checksum for name, checksum in plan["denied"].items()
    )


def run(plan, plan_sha, folder, wildcard, cache, out):
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw

    validate(plan)
    assert plan["assets"] == asset_hashes(folder, wildcard)
    assert plan["fingerprint"] == weights(ROOT / "checkpoints/latest")
    arrays = (
        install(folder / "guarded.so", folder),
        install(wildcard, folder, 3, 22, folder / "physical6-b22.bin", True),
    )
    addresses = [layers[3][1].ctypes.data for layers in arrays]
    guard = ColumnPC(folder / "guarded.so")
    extension = ColumnPC(wildcard)
    indexed, _ = compile_indexed(cache)
    assert digest(indexed) == plan["indexed"]
    factory, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
    assert len(packed.book.nodes) == 218965
    lib = load_library(indexed)
    treatment = h7_factory(factory, extension)
    result = dict(
        plan_sha256=plan_sha,
        assets=plan["assets"],
        fingerprint=plan["fingerprint"],
        arms=ARMS,
        cap=CAP,
        seeds=plan["seeds"],
        order=plan["order"],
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
        controllers = {
            a: make(
                host.fallback,
                packed,
                lib,
                copy(host.args),
                openings,
                finish_solver=guard,
            )
            for a, make in zip(ARMS, (factory, treatment), strict=True)
        }
        assert all(
            x.repair is factory.keywords["repair"]
            and x.salvage_factory is factory.keywords["salvage_factory"]
            for x in controllers.values()
        )
        try:
            for seed, order in zip(plan["seeds"], plan["order"], strict=True):
                for label in order:
                    actor, trace = controllers[label], []
                    game = run_episode(
                        actor, MatchedEnv(seed, PressureLaw(), CAP), CAP, True, trace
                    )
                    assert actor.finish.solver is guard
                    assert addresses == [layers[3][1].ctypes.data for layers in arrays]
                    game.update(seed=seed, trajectory=trace, book=actor.report(trace))
                    actor.close()
                    result[label].append(game)
                    write(out, result)
                    h7 = game["book"].get("wild_h7_queries", [])
                    print(
                        label,
                        seed,
                        game["locks"],
                        game["stop_reason"],
                        game["realized_attack"],
                        game["cashable_terminal_surge_potential"],
                        sum(q["played"] == 7 for q in h7),
                        flush=True,
                    )
        finally:
            for actor in controllers.values():
                actor.close()


def validate_certificates(game):
    trace = game["trajectory"]
    audit = []
    for query in game["book"].get("wild_h7_queries", []):
        assert query["graph_total"] > query["graph_win"]
        if query["status"] != "completed":
            continue
        i = query["lock"] - 1
        end = trace[i + 6]
        active, hold, *_ = end["pieces_before"]
        assert query["played"] == 7 and i >= 3 and not any(end["board"])
        assert (
            active == query["final_active"]
            and hold == query["final_hold"] == query["final_reserve"]
        )
        keys = end["keys"][: end["keys"].index(10) + 1]
        assert tuple(keys) == tuple(query["final_keys"])
        assert (keys[0] == 1) == (active != hold) and end["pieces_after"][1] == active
        before = trace[i - 1]["effect"][0]
        expected = (
            sum(e["effect"][3] for e in trace[i : i + 7])
            + payable(end["effect"][0])
            - payable(before)
        )
        assert expected == query["credit"] and expected >= max(0, query["target"])
        assert all(e["effect"][0] >= before for e in trace[i : i + 7])
        audit.append(
            dict(lock=i + 1, credit=expected, final=active, same_type=active == hold)
        )
    return audit


def verify(plan, plan_sha, raw, out):
    validate(plan)
    blob = raw.read_bytes()
    if raw.suffix == ".gz":
        blob = decompress(blob)
    data = json.loads(blob)
    assert data["plan_sha256"] == plan_sha and all(
        data[k] == plan[k] for k in ("assets", "fingerprint", "seeds", "order", "cap")
    )
    env, rules = core(), shapes_and_kicks()
    proof = dict(raw_sha256=sha256(blob).hexdigest(), arms={}, pairs=[])
    for label in ARMS:
        games = data[label]
        assert [g["seed"] for g in games] == plan["seeds"]
        for game in games:
            assert verify_keys(game, env, rules) == game["locks"]
            assert sum(ms > 100 for ms in game["timings"]) == game["misses"]
            assert all(ms <= 100 for ms in game["timings"][: game["locks"]])
        proof["arms"][label] = dict(
            totals=summarize(games),
            max_ms=max(ms for g in games for ms in g["timings"]),
            book_cycles=sum(g["book"]["completed"] for g in games),
            wild_queries=Counter(
                q["status"] for g in games for q in g["book"].get("wild_h7_queries", [])
            ),
            wild_certificates=[
                dict(seed=g["seed"], witnesses=validate_certificates(g)) for g in games
            ],
        )
    for a, b in zip(*(data[k] for k in ARMS), strict=True):
        row = paired(a, b)
        row["first_h7"] = next(
            (q["lock"] for q in b["book"]["wild_h7_queries"] if q["played"]), None
        )
        proof["pairs"].append(row)
    proof["paired"] = summarize_pairs(proof["pairs"], CAP)
    with out.open("x") as f:
        json.dump(proof, f, indent=2)
        f.write("\n")


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    for label, paths in (
        ("freeze", ("folder", "wildcard", "cpu", "output")),
        ("run", ("plan", "folder", "wildcard", "cache", "output")),
        ("verify", ("plan", "trace", "output")),
    ):
        cmd = commands.add_parser(label)
        for name in paths:
            cmd.add_argument(name, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.mode == "freeze":
        return freeze(args.folder, args.wildcard, args.cpu.resolve(), args.output)
    blob = args.plan.read_bytes()
    plan, stamp = json.loads(blob), sha256(blob).hexdigest()
    if args.mode == "run":
        return run(plan, stamp, args.folder, args.wildcard, args.cache, args.output)
    return verify(plan, stamp, args.trace, args.output)


if __name__ == "__main__":
    main()
