"""Play matched pocket interventions with the confirmed guarded attention controller."""

from argparse import ArgumentParser
from copy import copy
from gzip import compress, decompress
from hashlib import sha256
import json
from pathlib import Path


D = Path(__file__).resolve().parent
P = D / "pc_patterns"
FOLDER = D.parents[2] / "build/pc10-research/reverse-terminal"
CONFIRM = D / "live_terminal_finisher512_16_plan.json"
RAW = D / "live_terminal_finisher512_16.json.gz"
PAIRS = P / "floor_well_pairs01.json.gz"
CAP = 512


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(path):
    b = path.read_bytes()
    return json.loads(decompress(b) if path.suffix == ".gz" else b)


def make_plan():
    base = read(CONFIRM)
    rows = []
    hashes = {}
    for i, r in enumerate(read(PAIRS)["rows"]):
        source = (
            RAW if r["source"] == "well_discovery_seed.json.gz" else D / r["source"]
        )
        hashes[source.name] = digest(source)
        g = game(source, r)
        prefix = g["trajectory"][: r["lock"] - 1]
        factual = g["trajectory"][len(prefix)]
        assert factual["decision_reason"] in ("anytime_mcts", "anytime_prior")
        arms = {a: q["keys"][0] for a, q in r["branches"].items()}
        assert arms["factual"] == factual["keys"][: factual["keys"].index(10) + 1]
        rows.append(
            dict(
                source=source.name,
                arm=r["arm"],
                seed=r["seed"],
                lock=r["lock"],
                kind=r["name"],
                start_bank=prefix[-1]["effect"][0],
                order=["factual", "alternative"][:: 1 if i % 2 == 0 else -1],
                keys=arms,
            )
        )
    return dict(
        cap=CAP,
        controller="guarded",
        confirmation_sha=digest(CONFIRM),
        candidate_pairs_sha=digest(PAIRS),
        runner_sha=digest(Path(__file__)),
        dependencies={
            f: digest(D / f)
            for f in (
                "chosen_survival_fork.py",
                "visible_survival_follow.py",
                "public_mcts.py",
                "live_terminal_finisher_confirm.py",
            )
        },
        library_sha=base["binary_assets"]["guarded.so"],
        checkpoint=base["fingerprint"],
        sources=hashes,
        rows=rows,
    )


def game(source, r):
    (g,) = [g for g in read(source)[r["arm"]] if g["seed"] == r["seed"]]
    return g


def store(path, obj):
    blob = json.dumps(obj, separators=(",", ":")).encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(compress(blob, mtime=0) if path.suffix == ".gz" else blob)
    tmp.replace(path)


def run(plan, out):
    from chosen_survival_fork import PrescribedPlacements
    from live_terminal_finisher_confirm import (
        CHECKPOINT,
        PROFILE,
        BurstDepth4Overlay,
        allocate,
        install,
        ColumnPC,
        live_pc10,
        compile_indexed,
        load_library,
        weights,
    )
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from visible_survival_follow import core, real_replay, shapes_and_kicks

    original = read(CONFIRM)
    assert weights(CHECKPOINT) == plan["checkpoint"]
    assert all(
        digest(FOLDER / f) == original["binary_assets"][f]
        for f in (
            "guarded.so",
            "compact2",
            "compact3",
            "compactwords2",
            "compactwords3",
        )
    )
    table = install(FOLDER / "guarded.so", FOLDER)
    finisher = ColumnPC(FOLDER / "guarded.so")
    indexed, _ = compile_indexed(FOLDER.parent / "floor-well-live-indexed")
    assert digest(indexed) == original["indexed_sha256"]
    native = load_library(indexed)
    factory, packed, _, opening = allocate(BurstDepth4Overlay(), verify_cpu=True)
    assert len(packed.book.nodes) == 218965
    rules = shapes_and_kicks()
    env = core()
    result = dict(rows=[])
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
        player = factory(
            host.fallback,
            packed,
            native,
            copy(host.args),
            opening,
            finish_solver=finisher,
        )
        try:
            for r in plan["rows"]:
                g = game(D / r["source"], r)
                n = r["lock"] - 1
                prefix = g["trajectory"][:n]
                item = dict(seed=r["seed"], lock=r["lock"], kind=r["kind"], arms={})
                result["rows"].append(item)
                for arm in r["order"]:
                    sim = MatchedEnv(g["seed"], PressureLaw(), CAP)
                    fork = PrescribedPlacements(
                        player, sim, prefix, [tuple(r["keys"][arm])], rules
                    )
                    trace = []
                    episode = run_episode(fork, sim, CAP - n, True, trace)
                    assert player.finish.solver is finisher and table
                    if trace:
                        first = real_replay(g, n, [r["keys"][arm]], rules, env)[0]
                        assert (first["board"], first["hold"], first["effect"]) == (
                            trace[0]["board"],
                            trace[0]["pieces_after"][1],
                            trace[0]["effect"],
                        )
                    final = real_replay(
                        g, n, [t["keys"] for t in trace], rules, env, legal=False
                    )
                    assert all(
                        (s["board"], s["effect"], s["hold"])
                        == (t["board"], t["effect"], t["pieces_after"][1])
                        for s, t in zip(final, trace, strict=True)
                    )
                    episode.update(
                        starting_bank=r["start_bank"],
                        absolute_lock=n + episode["locks"],
                        trajectory=trace,
                    )
                    item["arms"][arm] = episode
                    store(out, result)
                    print(
                        r["seed"],
                        r["lock"],
                        r["kind"],
                        arm,
                        episode["stop_reason"],
                        episode["absolute_lock"],
                        episode["breaks"],
                        episode["realized_attack"],
                        episode["cashable_terminal_surge_potential"],
                        flush=True,
                    )
        finally:
            player.close()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    a = p.parse_args()
    if a.mode == "prepare":
        if a.plan.exists():
            p.error("Choose a fresh plan")
        store(a.plan, make_plan())
    else:
        if a.output is None or a.output.exists():
            p.error("Choose a fresh output")
        plan = read(a.plan)
        assert plan == make_plan()
        run(plan, a.output)


if __name__ == "__main__":
    main()
