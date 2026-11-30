"""Evaluate frozen policies on common reset seeds through the native rollout."""

import argparse
import json
from pathlib import Path
import numpy as np
from branches import Rollouts, reset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--seed", type=int, default=49000)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--guard", action="store_true")
    p.add_argument("--skip-incompatible", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--geometry", type=Path)
    group.add_argument("--afterstate", type=Path)
    p.add_argument("--blend", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=384)
    a = p.parse_args()
    seeds = list(
        map(
            int,
            np.random.default_rng(a.seed).choice(2**31 - 2, size=a.count, replace=False)
            + 1,
        )
    )
    out = {}
    geometry = None
    if a.geometry is not None:
        from geometry_fit import GeometryRanker

        geometry = GeometryRanker.from_file(a.geometry)

    if a.afterstate is not None:
        from afterstate_student import Ranker

        geometry = Ranker(a.afterstate, a.blend)

    for checkpoint in a.checkpoints:
        worlds = [reset(s, a.steps) for s in seeds]
        try:
            policy = Rollouts(checkpoint, guard=a.guard, geometry=geometry)
        except (ValueError, FileNotFoundError, AssertionError) as error:
            if not a.skip_incompatible:
                raise
            out[checkpoint] = dict(load_error=str(error))
            a.out.write_text(json.dumps(out, indent=2))
            print(checkpoint, type(error).__name__, str(error)[:180], flush=True)
            continue
        policy.play(worlds, a.steps)
        rows = [dict(seed=s, **w.summary()) for s, w in zip(seeds, worlds)]
        completed = sum(not w.died for w in worlds)
        locks = sum(w.locks for w in worlds)
        attack = sum(w.attack for w in worlds)
        bank = sum(w.bank for w in worlds if not w.died and w.bank >= 4)
        out[checkpoint] = dict(
            episodes=rows,
            geometry=str(a.geometry) if a.geometry else None,
            afterstate=str(a.afterstate) if a.afterstate else None,
            blend=a.blend if a.afterstate else None,
            completed=completed,
            risk_overrides=policy.guard_choices,
            locks=locks,
            realized=attack,
            ending_cashable=bank,
            rate=(attack + bank) / locks,
            breaks=sum(w.breaks for w in worlds),
            pcs=sum(w.pcs for w in worlds),
            paid_combo_clears=sum(w.paid_combos for w in worlds),
        )
        a.out.write_text(json.dumps(out, indent=2))
        print(
            checkpoint,
            {k: v for k, v in out[checkpoint].items() if k != "episodes"},
            flush=True,
        )


if __name__ == "__main__":
    main()
