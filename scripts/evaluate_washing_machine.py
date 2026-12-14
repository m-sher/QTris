"""Compare Washing Machine planning with the same beam on matched public games."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from statistics import median

import numpy as np

from qtris.search.washing_machine import WASH_MAX_KEYS, WashingMachine, orbit_frames
from qtris.survival.game import MatchedEnv, PressureLaw, surge_potential, timed_choice


def play(controller, seed, chance, horizon):
    with redirect_stdout(sys.stderr):
        env = MatchedEnv(seed, PressureLaw(chance), horizon, max_len=WASH_MAX_KEYS)
    observation = env.public()
    completed = []
    orbit_clears = 0
    times = []
    attack = productive = surge = 0
    try:
        for step in range(1, horizon + 1):
            decision, action, elapsed = timed_choice(
                controller, observation, max_len=WASH_MAX_KEYS
            )
            times.append(elapsed)
            if action is None:
                raise RuntimeError(
                    f"Controller stopped at seed {seed}, lock {step} ({elapsed:.1f} ms)"
                )
            if decision.first_wash == 1:
                orbit_frames(env, decision.keys)
            lock = env.play(action)
            observation = lock.observation
            if decision.first_wash == 1:
                completed.append(step)
                orbit_clears += int(lock.lines > 0)
            attack += lock.attack
            productive += lock.productive
            surge += lock.surge
            if lock.died:
                break
    finally:
        env.close()
    return dict(
        seed=seed,
        locks=step,
        died=lock.died,
        orbits=completed,
        orbit_clears=orbit_clears,
        attack=attack,
        productive=productive,
        surge=surge,
        bank=lock.bank,
        payable=0 if lock.died else surge_potential(lock.bank),
        median_ms=median(times),
        p95_ms=float(np.percentile(times, 95)),
        max_ms=max(times),
    )


def summarize(games):
    locks = sum(g["locks"] for g in games)
    washes = sum(len(g["orbits"]) for g in games)
    attack = sum(g["attack"] for g in games)
    payable = sum(g["payable"] for g in games)
    return dict(
        locks=locks,
        deaths=sum(g["died"] for g in games),
        completed=washes,
        orbit_clears=sum(g["orbit_clears"] for g in games),
        per_100=100 * washes / locks,
        realized_app=attack / locks,
        productive_app=sum(g["productive"] for g in games) / locks,
        surge_app=sum(g["surge"] for g in games) / locks,
        terminal_payable=payable,
        total_app=(attack + payable) / locks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 107)))
    parser.add_argument("--locks", type=int, default=256)
    parser.add_argument("--chance", type=float, nargs="+", default=[0.0, 0.15])
    args = parser.parse_args()
    if args.locks < 1:
        parser.error("--locks must be positive")
    for chance in args.chance:
        for pursue in (True, False):
            controller = WashingMachine(pursue=pursue)
            games = []
            for seed in args.seeds:
                game = play(controller, seed, chance, args.locks)
                games.append(game)
                print(
                    json.dumps(dict(chance=chance, pursue=pursue, game=game)),
                    flush=True,
                )
            print(
                json.dumps(
                    dict(chance=chance, pursue=pursue, summary=summarize(games))
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
