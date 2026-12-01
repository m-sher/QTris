"""Play matched live games with a policy projection on every eighth eligible fallback."""

from argparse import ArgumentParser
from functools import partial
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


class SparseProjection:
    def __init__(self, player, candidate):
        self.player = player
        self.bot = player.fallback
        self.search = self.bot._search
        self.decide = self.bot.decide_from_position
        net = self.bot.searcher.net
        self.kernel = net.score_top.kernel
        adjusted, _, scale = load_placement_checkpoint(
            resolve_checkpoint(candidate.resolve())
        )
        if scale != self.bot.return_scale:
            raise ValueError("The projections require different return scales")
        self.parent = self.kernel.numpy()
        self.alternate = adjusted.score_top.kernel.numpy()
        if np.array_equal(self.parent, self.alternate):
            raise ValueError("The policy projections are identical")
        for x, y in zip(net.weights, adjusted.weights, strict=True):
            if x is not self.kernel:
                np.testing.assert_array_equal(x.numpy(), y.numpy())
        self.bot.decide_from_position = self.choose

    def finish(self):
        if self.bot._job is not None:
            self.bot._job.result()

    def begin(self, treatment):
        self.finish()
        self.kernel.assign(self.parent)
        self.treatment = treatment
        self.in_slot = False
        self.eligible = 0
        self.log = []

    def choose(self, position, **kwargs):
        view = position.observation
        eligible = bool(
            view.b2b >= 4 and view.pieces[1] and not view.pending and view.board.any()
        )
        slot = eligible and self.eligible % 8 == 0
        self.eligible += int(eligible)
        event = dict(
            lock=len(self.player.reasons) + 1,
            eligible=eligible,
            slot=slot,
            submitted=False,
        )
        self.log.append(event)
        self.bot._search = partial(self.worker, event)
        return self.decide(position, **kwargs)

    def worker(self, event, position, indices, deadline, updates):
        event["submitted"] = True
        slot = event["slot"]
        if slot != self.in_slot:
            weights = self.alternate if slot and self.treatment else self.parent
            self.kernel.assign(weights)
            self.in_slot = slot
        return self.search(position, indices, deadline, updates)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--cap", type=int, default=192)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    if a.output.exists() or a.cap < 1 or a.count < 1 or a.offset < 0:
        p.error("Use a fresh output and a positive game count and cap")
    selected = Path("checkpoints/survival_sold_pc18_distill_01")
    candidate = Path("checkpoints/survival_fork_projection_01")
    seeds = [
        int.from_bytes(
            sha256(f"qtris-sparse-projection-v1/{i}".encode()).digest()[:8], "big"
        )
        % 2147483646
        + 1
        for i in range(a.offset, a.offset + a.count)
    ]
    d = Path(__file__).resolve().parent
    historical = set()
    for name in (
        "public_finish_retile_closed2649_dev08",
        "public_finish_retile_closed2649_rep08",
        "public_finish_retile_closed2649_long512_08",
        "fork_projection_fresh512_08",
    ):
        historical.update(json.loads((d / f"{name}.json").read_bytes())["seeds"])
    if set(seeds) & historical or len(set(seeds)) != len(seeds):
        raise ValueError("Seed collision")
    out = dict(
        cap=a.cap,
        seeds=seeds,
        arms={"selected": "sham", "sparse": "alternate on slots 1,9,17,..."},
        checkpoints={
            str(k): checkpoint_fingerprint(resolve_checkpoint(k.resolve()))
            for k in (selected, candidate)
        },
        selected=[],
        sparse=[],
    )
    with open_live_pc10(
        selected, cap=a.cap, planner="closed2649", known_zero_garbage=True
    ) as player:
        policy = SparseProjection(player, candidate)
        for i, seed in enumerate(seeds):
            for arm in ("selected", "sparse") if i % 2 == 0 else ("sparse", "selected"):
                policy.begin(arm == "sparse")
                tape = []
                row = run_episode(
                    player, MatchedEnv(seed, PressureLaw(), a.cap), a.cap, True, tape
                )
                policy.finish()
                row.update(
                    seed=seed,
                    trajectory=tape,
                    book=player.report(tape),
                    fallback_calls=policy.log,
                )
                out[arm].append(row)
                tmp = a.output.with_suffix(".partial")
                tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
                tmp.replace(a.output)
                print(
                    arm,
                    seed,
                    row["locks"],
                    row["breaks"],
                    row["misses"],
                    row["realized_plus_cashable_app"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
