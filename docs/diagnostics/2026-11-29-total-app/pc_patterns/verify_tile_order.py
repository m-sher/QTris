"""Replay disjoint improving arrangements as one continuous from-reset key sequence."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import numpy as np

from chain_audit import payable, shapes_and_kicks
from column_pc_repair import COLS
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import digest, lock_keys


def stitched(game, receipt, environment, rules):
    starts = set(receipt["disjoint_starts"])
    keys = {}
    inside = set()
    for route in receipt["windows"]:
        start = route["lock"]
        if start not in starts:
            continue
        for n, k in enumerate(route["keys"], start):
            if n in keys:
                raise ValueError("Overlapping replacement")
            keys[n] = k
            if n != start + len(route["keys"]) - 1:
                inside.add(n)
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=game["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()
    trajectory = []
    generated = 0
    for n, old in enumerate(game["trajectory"], 1):
        natural = lock_keys(keys.get(n, old["keys"]))
        action = [*natural, *([11] * (15 - len(natural)))]
        before = state.observation["pieces"].tolist()
        state = env._step(np.asarray(action, dtype=np.int64))
        b, c, pending = map(int, state.observation["b2b_combo_garbage"])
        effect = [
            b,
            c,
            int(state.reward["clear"]),
            int(state.reward["attack"]),
            int(env._episode_ended),
        ]
        board = ((env._board != 0) @ COLS).tolist()
        pieces = state.observation["pieces"].tolist()
        if pending or effect[-1]:
            raise ValueError("Invalid zero-pressure stitch")
        if n not in inside and (
            board != old["board"]
            or pieces != old["pieces_after"]
            or b < old["effect"][0]
            or c < old["effect"][1]
        ):
            raise ValueError("Stitched afterstate differs outside a replacement")
        trajectory.append(
            dict(
                keys=action,
                pieces_before=before,
                pieces_after=pieces,
                effect=effect,
                board=board,
            )
        )
        generated += effect[3]
    bank = payable(b)
    row = dict(
        seed=game["seed"],
        locks=len(trajectory),
        own_death=False,
        terminal_bank=b,
        realized_attack=generated,
        cashable_terminal_surge_potential=bank,
        breaks=0,
        censored=False,
        trajectory=trajectory,
    )
    checked = verify_keys(row, environment, rules)
    gain = (
        generated
        + bank
        - game["realized_attack"]
        - game["cashable_terminal_surge_potential"]
    )
    assert gain >= receipt["disjoint_gain"]
    return dict(
        seed=game["seed"],
        locks=checked,
        generated=generated,
        payable=bank,
        gain=gain,
        windows=len(starts),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source_directory", type=Path)
    p.add_argument("search", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    source = json.loads(a.search.read_bytes())
    env, rules = core(), shapes_and_kicks()
    games = []
    totals = Counter()
    for result in source["results"]:
        path = a.source_directory / result["file"]
        assert digest(path) == result["source_sha"]
        game = next(
            r
            for r in json.loads(path.read_bytes())[result["arm"]]
            if r["seed"] == result["seed"]
        )
        out = stitched(game, result, env, rules)
        totals.update({k: v for k, v in out.items() if k != "seed"})
        games.append(dict(file=path.name, arm=result["arm"], **out))
    a.output.write_text(
        json.dumps(
            dict(search_sha=digest(a.search), totals=totals, games=games), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
