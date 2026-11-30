"""Replay public book witnesses against the game, checking supply and hold on every lock."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from TetrisEnv.Moves import Keys

from qtris.survival.game import MatchedEnv, PressureLaw, surge_potential
from chain_frontier import offline


def replay(seed, trace, stream):
    game = MatchedEnv(seed, PressureLaw(), len(trace))
    obs = game.public()
    draw = holds = attack = breaks = combo = 0
    clears = Counter()
    for index, event in enumerate(trace, 1):
        active, held, *queue = map(int, obs["pieces"])
        if [active, *queue] != stream[draw : draw + 6]:
            raise ValueError(f"Public queue mismatch at lock {index}")
        keys = np.asarray(event["keys"], dtype=np.int64)
        use_hold = Keys.HOLD in keys
        holds += use_hold
        draw += 1 + int(use_hold and not held)
        played = game.play(keys)
        obs = played.observation
        if (
            played.died
            or draw != event["draw"]
            or obs["pieces"][1] != event["hold"]
            or event["hold"] != (active if use_hold else held)
        ):
            raise ValueError(f"Hold, draw or survival mismatch at lock {index}")
        breaks += played.broke
        combo += played.combo_uplift
        attack += played.attack
        if played.lines:
            clears[index] = played.lines
    bank = int(obs["b2b_combo_garbage"][0])
    if obs["board"].any() or breaks:
        raise ValueError("Expected a preserving empty-board completion")
    return dict(
        seed=seed,
        locks=len(trace),
        hold_uses=holds,
        final_hold=int(obs["pieces"][1]),
        final_bank=bank,
        attack=attack,
        total_app=(attack + surge_potential(bank)) / len(trace),
        combo_uplift=combo,
        clears=clears,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = json.loads(args.coverage.read_text())
    if report["start"] != dict(rows=[], hold=0, bank=-1, combo=-1, raw_offset=0):
        raise ValueError("Real reset replay expects empty initial resources")
    _, rng = offline().native_modules()
    results = []
    for row in report["public_witnesses"]:
        stream = offline().piece_stream(rng, row["seed"], report["locks"] + 9).tolist()
        results.append(replay(row["seed"], row["trace"], stream))
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
