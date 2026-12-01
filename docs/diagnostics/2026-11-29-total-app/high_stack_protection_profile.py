"""Compare the public high-stack filter with the original from-reset controller."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from public_mcts import run_episode
from qtris.survival import high_stack_protection
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.geometry_residual import checkpoint_hashes
from qtris.survival.live_pc10 import open_live_pc10
from qtris.training.attack_risk import resolve_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    raw = args.reference.read_bytes()
    source = json.loads(raw)
    seeds = source["seeds"] if args.seeds is None else args.seeds
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(source["seeds"]):
        parser.error("Expected unique seeds from the registered reference")
    cap = source["cap"]
    checkpoint = Path(source["checkpoint"])
    fingerprint = checkpoint_hashes(resolve_checkpoint(checkpoint))
    assert source["checkpoint_sha256"] == fingerprint
    cpuct = source["arms"]["puct_15"]
    arms = {"ordinary": False, "high_stack": True}
    result = dict(
        reference_sha256=sha256(raw).hexdigest(),
        guard_sha256=sha256(
            Path(high_stack_protection.__file__).read_bytes()
        ).hexdigest(),
        checkpoint=str(checkpoint),
        checkpoint_sha256=fingerprint,
        parameter="protect_high_stack",
        arms=arms,
        seeds=seeds,
        cap=cap,
        c_puct=cpuct,
        **{arm: [] for arm in arms},
    )
    with open_live_pc10(
        checkpoint, cap=cap, planner="closed2649", known_zero_garbage=True, cpuct=cpuct
    ) as player:
        for i, seed in enumerate(seeds):
            order = list(arms) if i % 2 == 0 else list(reversed(arms))
            for arm in order:
                player.args.protect_high_stack = arms[arm]
                trace = []
                game = run_episode(
                    player, MatchedEnv(seed, PressureLaw(), cap), cap, True, trace
                )
                book = player.report(trace)
                screened = book.get("high_stack_exclusions", ())
                for event in screened:
                    if event["lock"] <= len(trace):
                        played = tuple(
                            k for k in trace[event["lock"] - 1]["keys"] if k != 11
                        )
                        assert played not in event["keys"]
                game.update(
                    seed=seed,
                    trajectory=trace,
                    book=book,
                    excluded_roots=len(screened),
                )
                result[arm].append(game)
                stage = args.out.with_suffix(".tmp")
                stage.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                stage.replace(args.out)
                print(
                    arm,
                    seed,
                    game["locks"],
                    game["own_death"],
                    game["misses"],
                    len(screened),
                    game["realized_attack"],
                    game["cashable_terminal_surge_potential"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
