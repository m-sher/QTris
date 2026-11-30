import argparse
import os
from pathlib import Path

from qtris.config import TRAINING_CHECKPOINT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(prog="demo")
    parser.add_argument(
        "--replays", action="store_true", help="Open the archived replay gallery."
    )
    parser.add_argument(
        "--controller",
        choices=["mcts", "survival-first", "legacy-attention"],
        default="mcts",
    )
    parser.add_argument("--mode", choices=["single", "1v1"], default="single")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=f"Checkpoint directory or prefix (default: {TRAINING_CHECKPOINT_DIR}).",
    )
    parser.add_argument(
        "--geometry-residual",
        type=Path,
        help="Active-bank geometry bundle for legacy-attention.",
    )
    parser.add_argument(
        "--opponent",
        type=Path,
        default=None,
        help="Required for --mode 1v1. Opponent's checkpoint directory or prefix.",
    )
    parser.add_argument(
        "--num-simulations",
        type=int,
        default=None,
        help="MCTS simulations per move (default: checkpoint profile, otherwise 256). "
        "Single mode: 0 selects raw greedy policy without search or survival gating.",
    )
    parser.add_argument(
        "--c-puct",
        type=float,
        default=None,
        help="PUCT exploration constant (default: checkpoint profile, otherwise 1.5).",
    )
    parser.add_argument(
        "--leaves-per-round",
        type=int,
        default=None,
        help="Leaves collected per tree per net call "
        "(default: checkpoint profile, otherwise 8).",
    )
    parser.add_argument(
        "--four-wide",
        action="store_true",
        help="--mode single: play a 4-wide board. Columns 0-2 and 7-9 are held filled just "
        "below the death line, so only columns 3-6 are playable and the board stays 10 wide "
        "for the model.",
    )
    parser.add_argument(
        "--garbage-chance",
        type=float,
        default=0.15,
        help="per-step garbage chance for the chance model "
        "(0 = no garbage at all; ignored when --garbage-traces is set).",
    )
    parser.add_argument(
        "--garbage-traces",
        type=str,
        default=None,
        help="trace-replay garbage from this library dir "
        "(replaces the chance model; see train --garbage-traces).",
    )
    parser.add_argument(
        "--trace-tier",
        type=str,
        default=None,
        help="--garbage-traces: tier subdir to draw from "
        "(default: last sorted = strongest).",
    )
    parser.add_argument(
        "--max-game-steps",
        type=int,
        default=512,
        help="Moves to display; in 1v1, the duel is then called a draw (default: 512).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for the piece sequence and garbage (default: 0).",
    )
    args = parser.parse_args()

    if args.replays:
        from qtris.demo.replays import main as show_replays

        show_replays()
        return

    if args.num_simulations is not None and args.num_simulations < 0:
        parser.error("--num-simulations must be nonnegative.")
    if args.leaves_per_round is not None and not 1 <= args.leaves_per_round <= 16:
        parser.error("--leaves-per-round must be between 1 and 16.")
    if args.max_game_steps < 1:
        parser.error("--max-game-steps must be positive.")
    if args.four_wide and args.mode != "single":
        parser.error("--four-wide is only implemented for `demo --mode single`.")
    if args.geometry_residual and args.controller != "legacy-attention":
        parser.error("--geometry-residual requires --controller legacy-attention")

    if args.controller in {"survival-first", "legacy-attention"}:
        if args.four_wide or any(
            x is not None
            for x in (args.num_simulations, args.c_puct, args.leaves_per_round)
        ):
            parser.error(
                f"{args.controller} uses standard board rules and single-pass inference"
            )
        if args.controller == "legacy-attention":
            if args.checkpoint is None:
                parser.error("--controller legacy-attention requires --checkpoint")
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        else:
            args.checkpoint = args.checkpoint or Path("checkpoints/survival_first")
        from qtris.demo.survival_first import main as run

        run(args)
        return
    args.checkpoint = args.checkpoint or Path(TRAINING_CHECKPOINT_DIR)
    if args.mode == "1v1":
        if args.num_simulations == 0:
            parser.error(
                "--mode 1v1 requires MCTS; --num-simulations must be positive."
            )
        if args.opponent is None:
            parser.error("`demo --mode 1v1` requires --opponent.")
        from qtris.demo.placement_1v1 import main as run
    else:
        from qtris.demo.placement import main as run
    run(args)


if __name__ == "__main__":
    main()
