"""Measure the risk of usual play and an immediate surge on matched public futures."""

from argparse import ArgumentParser
from contextlib import contextmanager
from copy import copy
from gzip import compress
from pathlib import Path
import json
import sys

import numpy as np

from floor_well_live_forks import CAP, CONFIRM, D, FOLDER, digest, read

sys.path.insert(0, str(D / "pc_patterns"))
from chain_audit import payable, shapes_and_kicks
from floor_well_risk_worlds import DOMAIN, HORIZON, SAMPLES, worlds


def check(plan):
    assert (
        plan["domain"] == DOMAIN
        and plan["samples"] == SAMPLES
        and plan["horizon"] == HORIZON
    )
    assert all(digest(D / k) == v for k, v in plan["inputs"].items())
    for root in plan["roots"]:
        assert (
            root["worlds"] == worlds(root, SAMPLES)
            and root["lock"] + HORIZON - 1 <= CAP
        )


def source_for(root):
    name, arm = root["origins"][0]
    (g,) = [g for g in read(D / name)[arm] if g["seed"] == root["seed"]]
    return g


def validate_public(before, after, root):
    assert before["pieces"].tolist() == [
        root["known"][0],
        root["hold"],
        *root["known"][1:],
    ]
    assert before["b2b_combo_garbage"].tolist() == [root["bank"], root["combo"], 0]
    assert all(np.array_equal(before[k], after[k]) for k in before)


def smoke(plan):
    from verify_finish_polish import Controller, MatchedEnv, PressureLaw, restore
    from hybrid_recovery_forks import install_bags

    rules = shapes_and_kicks()
    checked = 0
    for r in plan["roots"]:
        g = source_for(r)
        env = MatchedEnv(g["seed"], PressureLaw(), CAP)
        bot = Controller()
        restore(bot, env, g["trajectory"][: r["index"]], rules)
        for draw in r["worlds"]:
            fork = env.fork()
            before = fork.public()
            install_bags(fork, draw, r["mask"])
            validate_public(before, fork.public(), r)
            p = fork.play(
                np.array(r["keys"] + [11] * (15 - len(r["keys"])), dtype=np.int64)
            )
            assert p.observation["pieces"].tolist() == [
                draw[1],
                r["after_hold"],
                *draw[2:7],
            ]
            assert [
                p.bank,
                int(p.observation["b2b_combo_garbage"][1]),
                p.lines,
                p.attack,
                int(p.died),
            ] == r["effect"]
            assert ((fork._board != 0) @ (1 << np.arange(10))).tolist() == r["after"]
            checked += 1
    assert "tensorflow" not in sys.modules
    return dict(
        worlds=checked,
        prefix_locks=sum(r["index"] for r in plan["roots"]),
        roots=len(plan["roots"]),
    )


@contextmanager
def guarded():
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

    receipt = read(CONFIRM)
    assert weights(CHECKPOINT) == receipt["fingerprint"]
    assert all(
        digest(FOLDER / f) == receipt["binary_assets"][f]
        for f in (
            "guarded.so",
            "compact2",
            "compact3",
            "compactwords2",
            "compactwords3",
        )
    )
    tables = install(FOLDER / "guarded.so", FOLDER)
    finisher = ColumnPC(FOLDER / "guarded.so")
    indexed, _ = compile_indexed(FOLDER.parent / "floor-well-live-indexed")
    assert digest(indexed) == receipt["indexed_sha256"]
    native = load_library(indexed)
    factory, packed, _, opening = allocate(BurstDepth4Overlay(), verify_cpu=True)
    assert len(packed.book.nodes) == 218965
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
            yield player
        finally:
            player.close()
            assert tables


def episode(player, root, g, draw, arm, rules):
    from chosen_survival_fork import PrescribedPlacements
    from hybrid_recovery_forks import install_bags
    from public_pressure_rescue_follow import step
    from qtris.survival.game import MatchedEnv, PressureLaw

    if player.fallback._job is not None:
        player.fallback._job.result()
    env = MatchedEnv(g["seed"], PressureLaw(), CAP)
    fork = PrescribedPlacements(
        player,
        env,
        g["trajectory"][: root["index"]],
        [root["keys"]] if arm == "spend" else [],
        rules,
    )
    fork.reset()
    before = env.public()
    install_bags(env, draw, root["mask"])
    validate_public(before, env.public(), root)
    trace = []
    hand = root["hold"]
    times = []
    stop = None
    arrivals = [(0, 0)] * CAP
    while len(trace) < HORIZON and stop is None:
        e, ms, stop = step(fork, env, arrivals, rules)
        times.append(ms)
        if e:
            if not trace and arm == "spend":
                assert e["board"] == root["after"] and e["effect"] == root["effect"]
            i = len(trace)
            assert e["pieces_before"] == [
                draw[i],
                hand,
                *draw[i + 1 : i + 6],
            ]
            hand = draw[i] if e["keys"][0] == 1 else hand
            assert e["pieces_after"] == [draw[i + 1], hand, *draw[i + 2 : i + 7]]
            trace.append(e)
    end = stop or "horizon"
    bank = (
        0
        if end == "death"
        else payable(trace[-1]["effect"][0])
        if end == "horizon"
        else None
    )
    return dict(
        arm=arm,
        stop=end,
        locks=len(trace),
        generated=sum(e["effect"][3] for e in trace),
        bank=bank,
        breaks=sum(e["broke"] for e in trace),
        max_ms=max(times),
        times=times,
        steps=trace,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "run"))
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output")
    plan = read(a.plan)
    check(plan)
    if a.mode == "smoke":
        report = dict(plan=digest(a.plan), runner=digest(Path(__file__)), **smoke(plan))
        a.out.write_text(json.dumps(report) + "\n")
        return
    rules = shapes_and_kicks()
    result = dict(plan=digest(a.plan), runner=digest(Path(__file__)), rows=[])
    with guarded() as player:
        for k, root in enumerate(plan["roots"]):
            g = source_for(root)
            for w, draw in enumerate(root["worlds"]):
                arms = ["usual", "spend"] if (k + w) % 2 == 0 else ["spend", "usual"]
                row = dict(root=k, world=w, arms={})
                for arm in arms:
                    row["arms"][arm] = episode(player, root, g, draw, arm, rules)
                result["rows"].append(row)
                tmp = a.out.with_suffix(".partial")
                tmp.write_bytes(
                    compress(
                        json.dumps(result, separators=(",", ":")).encode(),
                        compresslevel=1,
                        mtime=0,
                    )
                )
                tmp.replace(a.out)
                print(
                    k,
                    w,
                    [(a, v["stop"], v["locks"]) for a, v in row["arms"].items()],
                    flush=True,
                )


if __name__ == "__main__":
    main()
