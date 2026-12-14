"""Compare two preserving move orders after the first observed garbage rise."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import payable, shapes_and_kicks
from mcts_pc_options import lock_keys
from pressure_preterminal_audit import (
    Action,
    Position,
    exact_move,
    fast_holes,
    pad,
    project,
)
from pressure_two_lock_guard import PublicHistory
from public_pressure_verify import COLS, pressure_environment, pressure_events
from retro_reentry import load_rollout


@lru_cache(maxsize=20000)
def cost(board):
    columns = [0] * 10
    for y, row in enumerate(reversed(board), 1):
        while row:
            bit = row & -row
            columns[bit.bit_length() - 1] = y
            row ^= bit
    roughness = sum(abs(a - b) for a, b in zip(columns, columns[1:]))
    return sum(columns) + 2 * roughness + 8 * fast_holes(board)


def choose(engine, view, geometry_first):
    batch = engine.enumerate([view.board], [view.pieces], [view.bank], [view.combo])
    ranked = []
    for i in range(batch.offsets[0], batch.offsets[1]):
        action = Action(
            lock_keys(batch.keys[i].tolist()),
            tuple(batch.boards[i].tolist()),
            *map(int, batch.effects[i][:4]),
        )
        outcomes, _ = project(action, view.packets)
        alive = sum(live for _, live in outcomes)
        board_cost = cost(action.board)
        score = (-action.bank, -action.attack)
        order = (board_cost, *score) if geometry_first else (*score, board_cost)
        rank = (
            alive == 0,
            action.bank < view.bank,
            -alive / len(outcomes),
            *order,
            len(action.keys),
            action.keys,
        )
        ranked.append((rank, action))
    return min(ranked, key=lambda item: item[0])[1] if ranked else None


def play(engine, environment, game, rules, cap, geometry_first):
    seed = game["seed"]
    arrivals = list(pressure_events(seed, cap, 0.15))
    env = environment(seed, arrivals)
    state = env._reset()
    history = PublicHistory(rules)
    actual = Position(0, 0, 0, -1, -1, (0,) * 40, ())
    prefix = next(
        i for i, r in enumerate(game["trajectory"], 1) if r["pressure"]["pushed"]
    )
    path, totals, timings = [], Counter(), []
    died = False
    for i in range(cap):
        start = perf_counter()
        view = history.observe(state.observation)
        if i < prefix:
            action = history.transition(lock_keys(game["trajectory"][i]["keys"]))
        else:
            action = choose(engine, view, geometry_first)
            if action is None:
                raise ValueError("No executable action")
            if action != history.transition(action.keys):
                raise ValueError("Selected action differs from scalar key scoring")
        history.commit(action.keys)
        keys = pad(action.keys)
        if i >= prefix:
            timings.append(1000 * (perf_counter() - start))
        actual, died, pressure = exact_move(actual, action, view.pieces, arrivals[i])
        state = env._step(keys)
        observed = tuple(map(int, state.observation["b2b_combo_garbage"]))
        if (
            observed != (action.bank, action.combo, pressure[4])
            or tuple((env._board != 0) @ COLS) != actual.board
            or bool(env._episode_ended) != died
            or (i < prefix and list(actual.board) != game["trajectory"][i]["board"])
        ):
            raise ValueError("Independent transition differs from played keys")
        totals.update(
            locks=1,
            generated=action.attack,
            breaks=int(action.bank < view.bank),
            pcs=int(bool(action.lines and not any(action.board))),
            pushed=pressure[2],
            cancelled=pressure[1],
        )
        path.append(action.keys)
        if died:
            break
    return dict(
        seed=seed,
        prefix=prefix,
        died=died,
        payable=0 if died else payable(actual.bank),
        **totals,
        max_ms=max(timings),
        misses=sum(t > 100 for t in timings),
        keys=path,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output")
    raw = a.source.read_bytes()
    data = json.loads(raw)
    if data["pressure"]["law"] != "chance-0.15-uniform1to4-v1":
        raise ValueError("Expected uniform one-to-four packets at 15% per lock")
    engine = type(load_rollout())(max_holes=None)
    env, rules = pressure_environment(), shapes_and_kicks()
    results = {}
    for label, geometry_first in (("bank_first", False), ("geometry_first", True)):
        results[label] = []
        for game in data["episodes"]:
            row = play(engine, env, game, rules, data["cap"], geometry_first)
            print(label, {k: v for k, v in row.items() if k != "keys"}, flush=True)
            results[label].append(row)
    with a.out.open("x") as out:
        json.dump(dict(source_sha256=sha256(raw).hexdigest(), arms=results), out)
        out.write("\n")


if __name__ == "__main__":
    main()
