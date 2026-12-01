"""Run paired from-reset games with the two verified policy projections."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from distill_preview import checkpoint_fingerprint
from public_mcts import run_episode
from qtris.demo.loading import load_placement_checkpoint
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.live_pc10 import open_live_pc10
from qtris.training.attack_risk import resolve_checkpoint


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--challenge-seeds", type=int, nargs="+")
    p.add_argument("--first-arm", choices=("selected", "paired_fit"))
    a = p.parse_args()
    if a.seed_offset < 0 or a.count < 1 or a.cap < 1:
        p.error("Use positive count and cap, and a nonnegative seed offset")
    if a.output.exists():
        p.error("Choose a fresh output")
    if a.challenge_seeds and (
        a.seed_offset
        or a.count != 8
        or len(a.challenge_seeds) != len(set(a.challenge_seeds))
        or not all(1 <= seed <= 2147483646 for seed in a.challenge_seeds)
    ):
        p.error("Challenge mode takes unique legal seeds without count or offset")
    parent = Path("checkpoints/survival_sold_pc18_distill_01")
    seeds = [
        int.from_bytes(
            sha256(f"qtris-fork-projection-fresh-holdout-v1/{i}".encode()).digest()[:8],
            "big",
        )
        % 2147483646
        + 1
        for i in range(a.seed_offset, a.seed_offset + a.count)
    ]
    study = Path(__file__).resolve().parent
    historical = set()
    for name in [
        "public_finish_retile_closed2649_dev08",
        "public_finish_retile_closed2649_rep08",
        "public_finish_retile_closed2649_long512_08",
        "public_finish_salvage_replication_08",
        "public_finish_salvage_long512_08",
    ]:
        historical.update(json.loads((study / (name + ".json")).read_bytes())["seeds"])
    if a.seed_offset:
        for name in (
            "fork_projection_fresh512_08",
            "sparse_projection_192_08",
            "sparse_projection_512_08",
        ):
            historical.update(
                json.loads((study / (name + ".json")).read_bytes())["seeds"]
            )
    if a.challenge_seeds:
        seeds = a.challenge_seeds
    else:
        assert len(seeds) == len(set(seeds)) and not set(seeds) & historical
    pfx = resolve_checkpoint(a.candidate.resolve())
    adjusted, _, scale = load_placement_checkpoint(pfx)
    checkpoint_sha = {
        name: checkpoint_fingerprint(resolve_checkpoint(path.resolve()))
        for name, path in [("selected", parent), ("paired_fit", a.candidate)]
    }
    out = dict(
        cap=a.cap,
        seeds=seeds,
        arms={"selected": str(parent), "paired_fit": str(a.candidate)},
        fingerprints=checkpoint_sha,
        selected=[],
        paired_fit=[],
    )
    arms = ("selected", "paired_fit")
    if a.first_arm == "paired_fit":
        arms = arms[::-1]
    orders = [arms if i % 2 == 0 else arms[::-1] for i in range(len(seeds))]
    if a.challenge_seeds or a.first_arm:
        out["experiment"] = dict(
            seed_source="explicit_challenge" if a.challenge_seeds else "fresh_offset",
            seed_offset=None if a.challenge_seeds else a.seed_offset,
            order=orders,
        )
    with open_live_pc10(
        parent, cap=a.cap, planner="closed2649", known_zero_garbage=True
    ) as player:
        bot = player.fallback
        net = bot.searcher.net
        kernel = net.score_top.kernel
        values = {
            "selected": kernel.numpy(),
            "paired_fit": adjusted.score_top.kernel.numpy(),
        }
        assert float(scale) == float(bot.return_scale) and not np.array_equal(
            values["selected"], values["paired_fit"]
        )
        for x, y in zip(net.weights, adjusted.weights, strict=True):
            if x is not kernel:
                np.testing.assert_array_equal(x.numpy(), y.numpy())
        for seed, order in zip(seeds, orders, strict=True):
            for name in order:
                if bot._job is not None:
                    bot._job.result()
                kernel.assign(values[name])
                np.testing.assert_array_equal(kernel.numpy(), values[name])
                trajectory = []
                game = run_episode(
                    player,
                    MatchedEnv(seed, PressureLaw(), a.cap),
                    a.cap,
                    True,
                    trajectory,
                )
                game.update(
                    seed=seed, trajectory=trajectory, book=player.report(trajectory)
                )
                out[name].append(game)
                stage = a.output.with_suffix(".partial")
                stage.write_text(json.dumps(out, separators=(",", ":")) + "\n")
                stage.replace(a.output)
                print(
                    name,
                    seed,
                    game["locks"],
                    game["own_death"],
                    game["misses"],
                    game["realized_plus_cashable_app"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
