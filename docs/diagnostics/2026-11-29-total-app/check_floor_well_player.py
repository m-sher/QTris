"""Replay frozen interventions and the next eight seeds through public admission."""

from argparse import ArgumentParser
from time import perf_counter
import json
import sys

from floor_well_live_forks import CAP, D, digest, read

sys.path.insert(0, str(D / "pc_patterns"))
from verify_finish_polish import Controller, MatchedEnv, PressureLaw, restore
from floor_well_player import choose
from floor_well_risk96 import source_for
from floor_well_risk_worlds import first_exposure
from retro_reentry import load_rollout
from visible_survival_audit import shapes_and_kicks

import numpy as np


def verify(game, root, rules):
    bot = Controller()
    env = MatchedEnv(game["seed"], PressureLaw(), CAP)
    restore(bot, env, game["trajectory"][: root["index"]], rules)
    pos = bot.collect(env.public())
    start = perf_counter()
    c = choose(pos, bot._holes.count_holes)
    elapsed = 1000 * (perf_counter() - start)
    assert c is not None and c.is_hold == (root["keys"][0] == 1)
    p = env.play(np.array([*c.keys, *([11] * (15 - len(c.keys)))], dtype=np.int64))
    assert ((env._board != 0) @ (1 << np.arange(10))).tolist() == root["after"]
    assert p.observation["pieces"][1] == root["after_hold"]
    assert [
        p.bank,
        int(p.observation["b2b_combo_garbage"][1]),
        p.lines,
        p.attack,
        int(p.died),
    ] == root["effect"]
    return dict(
        seed=game["seed"],
        lock=root["lock"],
        bank=root["bank"],
        keys=c.keys,
        planned=root["keys"],
        effect=root["effect"],
        ms=elapsed,
    )


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("output", type=lambda s: D / s)
    args = ap.parse_args()
    rules = shapes_and_kicks()
    plan = D / "floor_well_risk96_plan01.json"
    h7 = D / "live_warm_h7_512_08.json.gz"
    seeds = read(h7)
    engine = load_rollout()
    groups = {}
    for arm in seeds["arms"]:
        rows = []
        for g in seeds[arm]:
            root = first_exposure(g, engine)
            result = verify(g, root, rules) if root else None
            rows.append(
                dict(
                    seed=g["seed"], locks=g["locks"], death=g["own_death"], offer=result
                )
            )
        groups[arm] = rows
    report = dict(
        plan=digest(plan),
        heldout=digest(h7),
        chooser=digest(D / "floor_well_player.py"),
        planned=[verify(source_for(r), r, rules) for r in read(plan)["roots"]],
        heldout_games=groups,
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
