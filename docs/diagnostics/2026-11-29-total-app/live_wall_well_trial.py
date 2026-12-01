"""Evaluate the wall-shaft restriction on the previously registered clean resets."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from unittest.mock import patch

from floor_well_live_forks import CAP, D, digest, read
from floor_well_player import EarlySurge, Guard
from floor_well_risk96 import source_for
import live_floor_well_trial as parent_trial

PARENT = D / "live_floor_well512_plan01.json"
STUDY = D / "floor_well_risk96_01.json.gz"


class WallGuard(Guard):
    def decide(self, position, lock, deadline):
        cap = position.observation.board[-2]
        if cap[0] and cap[-1]:
            return self.original.decide(position, lock, deadline)
        return super().decide(position, lock, deadline)


class WallSurge(EarlySurge):
    def reset(self):
        self.player.reset()
        assert self.player.visible_survival is not None
        self.player.visible_survival = WallGuard(self.player, self.cap)


def freeze():
    from verify_finish_polish import Controller, MatchedEnv, PressureLaw, restore
    from visible_survival_audit import shapes_and_kicks

    rules = shapes_and_kicks()
    plan = read(PARENT)
    evidence = read(STUDY)
    assert len(evidence["rows"]) == 72
    risk = read(parent_trial.RISK)
    cases = []
    for j, r in enumerate(risk["roots"]):
        game = source_for(r)
        env = MatchedEnv(r["seed"], PressureLaw(), CAP)
        fallback = Controller()
        restore(fallback, env, game["trajectory"][: r["index"]], rules)
        obs = fallback.collect(env.public())
        marker = object()
        prior = SimpleNamespace(plan=[], decide=lambda *_: marker)
        guard = WallGuard(
            SimpleNamespace(visible_survival=prior, fallback=fallback, attempt=None),
            CAP,
        )
        action = guard.decide(obs, r["lock"], perf_counter() + 1)
        wall = r["column"] in (0, 9)
        assert (action is not marker) == wall
        if wall:
            c = action[0]
            assert (
                tuple(r["keys"]) == c.keys and guard.spends[0]["effect"] == r["effect"]
            )
            assert guard.spends[0]["board"] == r["after"]
        worlds = [row["arms"] for row in evidence["rows"] if row["root"] == j]
        assert len(worlds) == 8
        cases.append(
            dict(
                seed=r["seed"],
                lock=r["lock"],
                column=r["column"],
                enabled=wall,
                usual=sum(x["usual"]["stop"] == "horizon" for x in worlds),
                spend=sum(x["spend"]["stop"] == "horizon" for x in worlds),
            )
        )
    plan.update(
        variant="wall_well",
        parent_plan=digest(PARENT),
        risk_study=digest(STUDY),
        geometry_preflight=cases,
        selection="Wall location was chosen after examining H96 usual versus early-spend outcomes. Interior cases remain with the original player.",
    )
    plan["inputs"][Path(__file__).name] = digest(Path(__file__))
    return plan


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["freeze", "run"])
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    args = ap.parse_args()
    if args.mode == "freeze":
        plan = freeze()
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
        return
    if not args.out or args.out.exists():
        ap.error("Choose a fresh output")
    plan = read(args.plan)
    assert plan["variant"] == "wall_well" and plan["parent_plan"] == digest(PARENT)
    assert plan["risk_study"] == digest(STUDY)
    assert all(
        plan[k] == read(PARENT)[k] for k in ("order", "seeds", "stress", "fresh")
    )
    with patch.object(parent_trial, "EarlySurge", WallSurge):
        parent_trial.run(plan, args.plan, args.out)


if __name__ == "__main__":
    main()
