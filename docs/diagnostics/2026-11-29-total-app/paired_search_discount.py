"""Compare two settings of one search parameter with the same live player on matched public games."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from public_mcts import run_episode
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.geometry_residual import checkpoint_hashes
from qtris.survival.live_pc10 import open_live_pc10
from qtris.training.attack_risk import resolve_checkpoint


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("references", type=Path, nargs="+")
    parser.add_argument(
        "--parameter", choices=("gamma", "c_puct", "fpu"), default="gamma"
    )
    args = parser.parse_args()
    arms = {
        "gamma": [("gamma_097", 0.97), ("gamma_100", 1.0)],
        "c_puct": [("puct_15", 1.5), ("puct_30", 3.0)],
        "fpu": [("fpu_04", 0.4), ("fpu_0", 0.0)],
    }[args.parameter]
    if args.output.exists():
        parser.error("Choose a fresh output")
    reports = [json.loads(p.read_bytes()) for p in args.references]
    seeds = [seed for ref in reports for seed in ref["seeds"]]
    assert len(set(seeds)) == len(seeds)
    checkpoint = Path("checkpoints/survival_sold_pc18_distill_01")
    fingerprint = checkpoint_hashes(resolve_checkpoint(checkpoint))
    cap = reports[0]["cap"]
    for report in reports:
        assert report["checkpoint_sha256"] == fingerprint and report["cap"] == cap
        assert not report.get("pressure")
    output = dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=fingerprint,
        cap=cap,
        seeds=seeds,
        inputs={p.name: sha256(p.read_bytes()).hexdigest() for p in args.references},
        parameter=args.parameter,
        arms=dict(arms),
        **{name: [] for name, _ in arms},
    )
    with open_live_pc10(
        checkpoint, cap=cap, planner="closed2649", known_zero_garbage=True
    ) as player:
        cfg = player.fallback.searcher.cfg
        assert getattr(cfg, args.parameter) == arms[0][1] and cfg.total_attack_credit
        for i, seed in enumerate(seeds):
            for name, value in reversed(arms) if i % 2 else arms:
                setattr(cfg, args.parameter, value)
                trajectory = []
                episode = run_episode(
                    player, MatchedEnv(seed, PressureLaw(), cap), cap, True, trajectory
                )
                episode.update(
                    seed=seed, trajectory=trajectory, book=player.report(trajectory)
                )
                output[name].append(episode)
                stage = args.output.with_suffix(".tmp")
                stage.write_text(json.dumps(output, separators=(",", ":")) + "\n")
                stage.replace(args.output)
                print(
                    name,
                    seed,
                    episode["locks"],
                    episode["own_death"],
                    episode["misses"],
                    episode["realized_plus_cashable_app"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
