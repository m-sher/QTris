"""Freeze public pocket exposures and lawful futures before measuring surge risk."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from random import Random
import json

from floor_well_census import pocket
from floor_well_recurrence import D, PANEL_GROUPS, all_arms, load
from mcts_pc_options import lock_keys
from retro_book import revealed
from retro_reentry import load_rollout
from visible_survival_audit import (
    height,
    fast_holes,
    shapes_and_kicks,
    real_replay,
    core,
)


DOMAIN = "qtris-pocket-held-I-risk-96-v1"
HORIZON = 96
SAMPLES = 8


def first_exposure(game, engine):
    mask = 0
    for i, event in enumerate(game["trajectory"]):
        q = event["pieces_before"]
        active, hold, *preview = q
        if not i:
            mask = revealed(mask, [active, *preview])
            continue
        prev = game["trajectory"][i - 1]
        before = prev["board"]
        bank, combo = prev["effect"][:2]
        used = 1 + int(prev["keys"][0] == 1 and not prev["pieces_before"][1])
        mask = revealed(mask, preview[-used:])
        if not hold or bank < 4 or 1 not in (active, hold):
            continue
        depth, col = pocket(before)
        if depth < 4 or height(before) < 12:
            continue
        x = engine.enumerate([before], [q], [bank], [combo])
        prior_holes = fast_holes(tuple(before))
        choices = []
        for n, e in enumerate(x.effects.tolist()):
            if e[4] or e[0] >= bank or e[2] < 3:
                continue
            keys = lock_keys(x.keys[n].tolist())
            kind = hold if keys[0] == 1 else active
            board = tuple(x.boards[n].tolist())
            if (
                kind != 1
                or not (board[-1] & (1 << col))
                or height(board) > height(before)
                or fast_holes(board) > prior_holes + 2
            ):
                continue
            choices.append((float(x.board_cost[n]), keys, n))
        if choices:
            _, keys, j = min(choices)
            return dict(
                index=i,
                lock=i + 1,
                board=before,
                known=[active, *preview],
                mask=mask,
                hold=hold,
                bank=bank,
                combo=combo,
                depth=depth,
                height=height(before),
                column=col,
                keys=keys,
                after=x.boards[j].tolist(),
                effect=x.effects[j].tolist(),
                after_hold=int(x.next_pieces[j, 1]),
            )


def worlds(root, count):
    out = []
    for n in range(count):
        rng = Random(f"{DOMAIN}/{root['seed']}/{root['lock']}/{n}")
        first = [p for p in range(1, 8) if (root["mask"] or 127) & (1 << (p - 1))]
        rng.shuffle(first)
        assert revealed(root["mask"], first) == 0
        draw = root["known"] + first
        while len(draw) < HORIZON + 20:
            bag = list(range(1, 8))
            rng.shuffle(bag)
            draw.extend(bag)
        out.append(draw)
    assert len(set(map(tuple, out))) == count
    return out


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a fresh plan")
    files = [name for names in PANEL_GROUPS.values() for name in names] + [
        "live_terminal_finisher512_16.json.gz"
    ]
    sources = {}
    roots = []
    seen = {}
    games = 0
    rules = shapes_and_kicks()
    env = core()
    engine = load_rollout()
    for name in files:
        path = D / name
        sources[name] = sha256(path.read_bytes()).hexdigest()
        for arm, group in all_arms(load(path)).items():
            for game in group:
                games += 1
                r = first_exposure(game, engine)
                if r is None:
                    continue
                ident = (
                    game["seed"],
                    r["index"],
                    tuple(r["board"]),
                    tuple(r["known"]),
                    r["mask"],
                    r["hold"],
                    r["bank"],
                    r["combo"],
                )
                if ident in seen:
                    roots[seen[ident]]["origins"].append([name, arm])
                    continue
                seen[ident] = len(roots)
                r.update(seed=game["seed"], origins=[[name, arm]])
                (proof,) = real_replay(game, r["index"], [r["keys"]], rules, env)
                assert (proof["board"], proof["effect"], proof["hold"]) == (
                    r["after"],
                    r["effect"],
                    r["after_hold"],
                )
                r["worlds"] = worlds(r, SAMPLES)
                roots.append(r)
    plan = dict(
        domain=DOMAIN,
        horizon=HORIZON,
        samples=SAMPLES,
        screened=games,
        inputs=sources,
        controller="guarded wildcard197 attention MCTS",
        arms=["usual", "spend"],
        roots=roots,
    )
    with a.output.open("x") as f:
        json.dump(plan, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
