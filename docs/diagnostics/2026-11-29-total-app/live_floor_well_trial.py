"""Pair the public floor-well release and its parent from reset on clean seeds."""

from argparse import ArgumentParser
from gzip import compress
from hashlib import sha256
import json
from pathlib import Path

from floor_well_live_forks import CAP, CONFIRM, D, digest, read
from floor_well_player import EarlySurge, REASON
from floor_well_risk96 import guarded

DOMAIN = "qtris-public-floor-well-from-reset-v1"
STRESS = [1153409287, 1975973, 426611062, 626294333, 465936900]
ARMS = ["guarded", "early_surge"]
PREFLIGHT = D / "floor_well_player_preflight01.json"
RISK = D / "floor_well_risk96_plan01.json"


def freeze():
    from live_burst_trial import denylist

    proof = read(PREFLIGHT)
    assert all(x["keys"] == x["planned"] for x in proof["planned"])
    assert len(proof["planned"]) == 9
    _, used = denylist()
    fresh = [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(16)
    ]
    assert len(set(fresh)) == 16 and set(fresh).isdisjoint(used | set(STRESS))
    seeds = [*STRESS, *fresh]
    return dict(
        domain=DOMAIN,
        cap=CAP,
        arms=ARMS,
        stress=STRESS,
        fresh=fresh,
        seeds=seeds,
        order=[ARMS[:: 1 if i % 2 == 0 else -1] for i in range(len(seeds))],
        known_zero_garbage=True,
        deadline_ms=100,
        risk_horizon=96,
        inputs={
            p.name: digest(p)
            for p in (
                Path(__file__),
                D / "floor_well_player.py",
                PREFLIGHT,
                CONFIRM,
                RISK,
                D / "check_floor_well_player.py",
                D / "floor_well_risk96.py",
                D / "live_warm_h7_512_08_verified.json",
            )
        },
        outcomes=[
            "survival",
            "B2B breaks with trigger and terminal bank",
            "generated and payable per played and scheduled lock",
        ],
    )


def spend_ledger(offers, trace, stop_reason):
    committed, late = [], None
    for offer in offers:
        lock = offer["lock"]
        assert lock > 1 and trace[lock - 2]["effect"][0] == offer["bank"]
        if lock == len(trace) + 1:
            assert stop_reason == "deadline" and late is None
            late = offer
            continue
        event = trace[lock - 1]
        keys = tuple(offer["keys"])
        assert event["decision_reason"] == REASON
        assert tuple(event["keys"][: len(keys)]) == keys
        assert event["board"] == offer["board"] and event["effect"] == offer["effect"]
        committed.append(offer)
    assert len(committed) == sum(x["decision_reason"] == REASON for x in trace)
    return committed, late


def run(plan, path, out):
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw

    assert plan["domain"] == DOMAIN and plan["cap"] == CAP and plan["arms"] == ARMS
    assert all(digest(D / n) == h for n, h in plan["inputs"].items())
    trial = dict(
        plan_sha256=digest(path),
        seeds=plan["seeds"],
        cap=CAP,
        arms=ARMS,
        fingerprint=read(CONFIRM)["fingerprint"],
        guarded=[],
        early_surge=[],
    )
    with guarded() as parent:
        candidate = EarlySurge(parent, CAP)
        for seed, order in zip(plan["seeds"], plan["order"], strict=True):
            for name in order:
                actor = candidate if name == "early_surge" else parent
                tr = []
                g = run_episode(
                    actor, MatchedEnv(seed, PressureLaw(), CAP), CAP, True, tr
                )
                book = parent.report(tr)
                offers = parent.visible_survival.spends if actor is candidate else []
                spends, late = spend_ledger(offers, tr, g["stop_reason"])
                g.update(
                    seed=seed,
                    trajectory=tr,
                    book=book,
                    floor_well_spends=spends,
                    floor_well_deadline_offer=late,
                )
                trial[name].append(g)
                stage = out.with_suffix(".partial")
                stage.write_bytes(
                    compress(
                        json.dumps(trial, separators=(",", ":")).encode(),
                        compresslevel=1,
                        mtime=0,
                    )
                )
                stage.replace(out)
                print(
                    name,
                    seed,
                    g["locks"],
                    g["stop_reason"],
                    g["realized_attack"],
                    g["cashable_terminal_surge_potential"],
                    len(spends),
                    flush=True,
                )
                parent.close()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "run"])
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    args = p.parse_args()
    if args.mode == "freeze":
        plan = freeze()
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
    else:
        if not args.out or args.out.exists():
            p.error("Choose a fresh output")
        run(read(args.plan), args.plan, args.out)


if __name__ == "__main__":
    main()
