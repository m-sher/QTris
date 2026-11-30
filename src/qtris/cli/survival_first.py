"""Train or evaluate the observation-limited placement player."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(prog="survival-first")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "qualify"):
        cmd = commands.add_parser(name)
        cmd.add_argument(
            "--seed",
            type=int,
            default={"train": 100, "evaluate": 0, "qualify": 10000}[name],
        )
        cmd.add_argument(
            "--episodes", type=positive, default=2 if name == "train" else 3
        )
        cmd.add_argument(
            "--chance",
            type=float,
            default=0,
            help="Exogenous arrival probability per lock",
        )
        cmd.add_argument("--traces", type=Path, help="Directory of .npy attack traces")
        if name == "train":
            cmd.add_argument(
                "--output", type=Path, default=Path("checkpoints/survival_first")
            )
            cmd.add_argument(
                "--initial",
                type=Path,
                help="Continue from an existing bundle into a fresh output",
            )
            cmd.add_argument(
                "--roots",
                type=positive,
                default=3,
                help="Paired training roots per episode",
            )
            cmd.add_argument("--alternatives", type=positive, default=3)
            cmd.add_argument("--stride", type=positive, default=8)
            cmd.add_argument("--learning-rate", type=float, default=0.001)
        else:
            cmd.add_argument("--checkpoint", type=Path)
            cmd.add_argument("--steps", type=positive, default=192)
            if name == "evaluate":
                cmd.add_argument(
                    "--controller",
                    choices=("survival-first", "legacy-attention"),
                    default="survival-first",
                )
                cmd.add_argument(
                    "--geometry-residual",
                    type=Path,
                    help="Active-bank geometry bundle for legacy-attention",
                )
            else:
                cmd.add_argument(
                    "--groups",
                    nargs="+",
                    choices=["pending", "no_pending"],
                    required=True,
                )
    cmd = commands.add_parser("imitate", help="Train on fallback and learner games")
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--seed", type=int, default=20000)
    cmd.add_argument("--episodes", type=positive, default=32, help="Games per stage")
    cmd.add_argument("--steps", type=positive, default=96)
    cmd.add_argument("--epochs", type=positive, default=12, help="Epochs per stage")
    cmd.add_argument("--batch-size", type=positive, default=32)
    cmd.add_argument("--learning-rate", type=float, default=0.002)
    cmd = commands.add_parser("review-imitation", help="Compare held-out paired games")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--seed", type=int, default=24000)
    cmd.add_argument("--episodes", type=positive, default=12)
    cmd.add_argument("--steps", type=positive, default=192)
    args = parser.parse_args()
    seed_count = args.episodes * (2 if args.command == "imitate" else 1)
    if args.seed < 0 or args.seed + seed_count > 2**31 - 1:
        parser.error("seed range must fit the native generator")
    if getattr(args, "traces", None) and args.chance:
        parser.error("choose either trace pressure or chance pressure")
    if args.command in {"train", "imitate"} and not 0 < args.learning_rate <= 1:
        parser.error("learning rate must be in (0, 1]")
    if (
        getattr(args, "geometry_residual", None)
        and args.controller != "legacy-attention"
    ):
        parser.error("--geometry-residual requires --controller legacy-attention")
    if getattr(args, "controller", None) == "legacy-attention":
        if args.checkpoint is None:
            parser.error("--controller legacy-attention requires --checkpoint")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif args.command in {"evaluate", "qualify"} and args.checkpoint is None:
        args.checkpoint = Path("checkpoints/survival_first")
    with redirect_stdout(sys.stderr):
        from qtris.survival.experiment import evaluate, qualify, train
        from qtris.survival.imitation_run import imitate, review

        result = {
            "train": train,
            "evaluate": evaluate,
            "qualify": qualify,
            "imitate": imitate,
            "review-imitation": review,
        }[args.command](args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
