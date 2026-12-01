import argparse
from math import isfinite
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
        choices=["mcts", "survival-first", "legacy-attention", "public-mcts"],
        default="mcts",
        help="public-mcts uses the standard solo board.",
    )
    parser.add_argument("--mode", choices=["single", "1v1"], default="single")
    parser.add_argument(
        "--search-budget-ms",
        type=float,
        help="Public MCTS search budget (default 72 ms).",
    )
    parser.add_argument(
        "--pc-prior-bonus",
        type=float,
        help="Public MCTS prior bonus per surplus credit on an immediate perfect clear (default 0).",
    )
    parser.add_argument(
        "--pc10-planner",
        nargs="?",
        const="reference",
        choices=("reference", "closed2649", "wildcard197-guarded"),
        help="Use a public PC10 planner profile. The bare flag selects reference.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=f"Checkpoint directory or prefix. Required for legacy-attention and "
        f"public-mcts. The mcts default is {TRAINING_CHECKPOINT_DIR}.",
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
        help="MCTS simulations per move (128 for public-mcts by default, otherwise "
        "the checkpoint profile or 256). With mcts in single mode, 0 selects the raw "
        "greedy policy without search or survival gating.",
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
        help="Leaves per tree per net call (8 for public-mcts by default, otherwise "
        "the checkpoint profile or 8).",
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
        default=None,
        help="Per-step garbage chance. Defaults to 0.15, or 0 for public-mcts. "
        "Ignored when --garbage-traces is set.",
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
        help="Maximum displayed locks (default 512, open-ended with --pc10-planner).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for the piece sequence and garbage (default: 0).",
    )
    args = parser.parse_args()

    if args.replays:
        if args.pc10_planner:
            parser.error("--pc10-planner requires live --controller public-mcts play")
        from qtris.demo.replays import main as show_replays

        show_replays()
        return

    if args.num_simulations is not None and args.num_simulations < 0:
        parser.error("--num-simulations must be nonnegative.")
    if args.leaves_per_round is not None and not 1 <= args.leaves_per_round <= 16:
        parser.error("--leaves-per-round must be between 1 and 16.")
    if args.pc10_planner and args.controller != "public-mcts":
        parser.error("--pc10-planner requires --controller public-mcts")
    if args.max_game_steps is None and not args.pc10_planner:
        args.max_game_steps = 512
    if args.max_game_steps is not None and args.max_game_steps < 1:
        parser.error("--max-game-steps must be positive.")
    if args.four_wide and args.mode != "single":
        parser.error("--four-wide is only implemented for `demo --mode single`.")
    if args.geometry_residual and args.controller != "legacy-attention":
        parser.error("--geometry-residual requires --controller legacy-attention")
    if args.garbage_chance is None:
        args.garbage_chance = 0.0 if args.controller == "public-mcts" else 0.15
    if args.controller != "public-mcts" and (
        args.search_budget_ms is not None or args.pc_prior_bonus is not None
    ):
        parser.error(
            "--search-budget-ms and --pc-prior-bonus require --controller public-mcts"
        )
    if args.search_budget_ms is not None and not 0 < args.search_budget_ms <= 100:
        parser.error("--search-budget-ms must be in (0, 100]")
    if args.pc_prior_bonus is not None and (
        not isfinite(args.pc_prior_bonus) or args.pc_prior_bonus < 0
    ):
        parser.error("--pc-prior-bonus must be finite and nonnegative")

    if args.controller == "public-mcts":
        if args.mode != "single" or args.four_wide or args.garbage_traces is not None:
            parser.error(
                "--controller public-mcts requires standard solo play with chance-based garbage"
            )
        if not 0 <= args.garbage_chance <= 1:
            parser.error("--garbage-chance must be between 0 and 1")
        if args.checkpoint is None:
            parser.error("--controller public-mcts requires --checkpoint")
        if args.pc10_planner:
            if args.pc10_planner == "wildcard197-guarded":
                from qtris.survival.live_wildcard197 import (
                    require_wildcard_checkout as require_checkout,
                )
            else:
                from qtris.survival.live_pc10 import require_checkout

            try:
                require_checkout()
            except (OSError, RuntimeError) as exc:
                parser.error(str(exc))
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault(
            "TF_NUM_INTRAOP_THREADS",
            "1" if args.pc10_planner == "wildcard197-guarded" else "2",
        )
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        from qtris.demo.survival_first import main as run

        run(args)
        return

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
