import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from qtris.cli._validation import (
    FLOAT32_MAX,
    leaves_per_round,
    nonnegative_int,
    number,
    positive_int,
    probability,
)
from qtris.config import TRAINING_CHECKPOINT_DIR

_CONTROLLERS = (
    "mcts",
    "survival-first",
    "legacy-attention",
    "public-mcts",
    "washing-machine",
)
_MODES = ("single", "1v1")


def _parser(argv: Sequence[str] | None) -> argparse.ArgumentParser:
    selector = argparse.ArgumentParser(prog="demo", add_help=False, allow_abbrev=False)
    selector.add_argument("--replays", nargs="?", const=True, type=Path)
    selector.add_argument("--controller", choices=_CONTROLLERS, default="mcts")
    selector.add_argument("--mode", choices=_MODES, default="single")
    selected, _ = selector.parse_known_args(argv)
    parser = argparse.ArgumentParser(prog="demo", allow_abbrev=False)
    if selected.replays:
        parser.add_argument(
            "--replays",
            nargs="?",
            const=True,
            type=Path,
            metavar="PATH",
            help="Open the gallery or inspect a local TETR.IO JSON recording.",
        )
        return parser

    parser.epilog = "Choose --controller NAME --help or --replays for the gallery."
    public = selected.controller == "public-mcts"
    if public and selected.mode == "1v1":
        parser.error("--controller public-mcts requires standard solo play.")
    duel = selected.mode == "1v1" and not public
    parser.add_argument("--controller", choices=_CONTROLLERS, default="mcts")
    parser.add_argument(
        "--mode", choices=("single",) if public else _MODES, default="single"
    )
    if selected.controller != "washing-machine":
        parser.add_argument(
            "--checkpoint",
            type=Path,
            help="Path required for legacy-attention and public-mcts.",
        )
    parser.add_argument(
        "--max-game-steps",
        type=positive_int,
        help="Maximum displayed locks (default 512).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for the piece sequence and garbage."
    )
    if duel and selected.controller != "washing-machine":
        parser.add_argument(
            "--opponent",
            type=Path,
            help="Opponent checkpoint. Required for MCTS duels.",
        )
    elif not duel:
        parser.add_argument(
            "--garbage-chance",
            type=probability,
            help=f"Per-step garbage chance (default {0 if public else 0.15}).",
        )
        if not public:
            parser.add_argument(
                "--garbage-traces", help="Directory of replay garbage traces."
            )
            parser.add_argument(
                "--trace-tier", help="Select a subdirectory of --garbage-traces."
            )
    if selected.controller in {"mcts", "public-mcts"}:
        greedy = selected.controller == "mcts" and not duel
        sims_help = "MCTS simulations per move (default: checkpoint profile or 256)."
        if greedy:
            sims_help += (
                " Use 0 for raw greedy policy without search or survival gating."
            )
        if public:
            sims_help = (
                "Public simulations per move (default 128, or 256 with PC10). "
                "Use 0 to skip regular public search rounds."
            )
        parser.add_argument(
            "--num-simulations",
            type=positive_int if duel else nonnegative_int,
            help=sims_help,
        )
        parser.add_argument(
            "--leaves-per-round",
            type=leaves_per_round,
            help="Leaves per tree per net call.",
        )
    if selected.controller == "mcts" and not duel:
        parser.add_argument(
            "--four-wide", action="store_true", help="Play a 4-wide board."
        )
    if selected.controller == "legacy-attention":
        parser.add_argument(
            "--geometry-residual", type=Path, help="Active-bank geometry bundle."
        )
    if public:
        parser.add_argument(
            "--search-budget-ms",
            type=number(0, 100, inclusive=False),
            help="Public MCTS search budget in milliseconds.",
        )
        parser.add_argument(
            "--pc-prior-bonus",
            type=number(0, FLOAT32_MAX),
            help="Prior bonus per surplus credit on an immediate perfect clear.",
        )
        parser.add_argument(
            "--pc10-planner",
            nargs="?",
            const="reference",
            choices=("reference", "closed2649", "wildcard197-guarded"),
            help="Open-ended unless capped. A bare flag selects reference.",
        )
    return parser


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _parser(argv)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        options = {
            token.partition("=")[0] for token in unknown if token.startswith("--")
        }
        controller = getattr(args, "controller", None)
        if controller == "public-mcts" and options & {
            "--four-wide",
            "--garbage-traces",
            "--trace-tier",
            "--opponent",
        }:
            parser.error("--controller public-mcts requires standard solo play.")
        if "--pc10-planner" in options:
            parser.error("--pc10-planner requires --controller public-mcts.")
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if getattr(args, "replays", False):
        return args

    public = args.controller == "public-mcts"
    duel = args.mode == "1v1"
    args.pc10_planner = getattr(args, "pc10_planner", None)
    if args.max_game_steps is None and not args.pc10_planner:
        args.max_game_steps = 512
    if (
        args.controller in {"legacy-attention", "public-mcts"}
        and args.checkpoint is None
    ):
        parser.error(f"--controller {args.controller} requires --checkpoint.")
    if args.controller == "mcts" and duel and args.opponent is None:
        parser.error("demo --mode 1v1 requires --opponent.")
    if args.controller == "legacy-attention" and not duel:
        args.opponent = None
    if not duel:
        traces = getattr(args, "garbage_traces", None)
        if traces is not None:
            if not traces:
                parser.error("--garbage-traces requires a directory path.")
            if args.trace_tier == "":
                parser.error("--trace-tier requires a tier name.")
            if args.garbage_chance is not None:
                parser.error("--garbage-chance conflicts with --garbage-traces.")
        elif getattr(args, "trace_tier", None) is not None:
            parser.error("--trace-tier requires --garbage-traces.")
        if args.garbage_chance is None:
            args.garbage_chance = 0.0 if public else 0.15
    if (
        args.controller == "mcts"
        and args.num_simulations == 0
        and args.leaves_per_round is not None
    ):
        parser.error("--leaves-per-round requires positive --num-simulations.")
    if public and args.pc10_planner:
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
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if getattr(args, "replays", False):
        from qtris.demo.replays import main as show_replays

        if args.replays is True:
            show_replays()
        else:
            show_replays(args.replays)
        return
    if args.controller == "public-mcts":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault(
            "TF_NUM_INTRAOP_THREADS",
            "1" if args.pc10_planner == "wildcard197-guarded" else "2",
        )
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    elif args.controller == "legacy-attention":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif args.controller == "survival-first":
        args.checkpoint = args.checkpoint or Path("checkpoints/survival_first")
    elif args.controller == "mcts":
        args.checkpoint = args.checkpoint or Path(TRAINING_CHECKPOINT_DIR)

    if args.controller != "mcts":
        from qtris.demo.survival_first import main as run
    elif args.mode == "1v1":
        from qtris.demo.placement_1v1 import main as run
    else:
        from qtris.demo.placement import main as run
    run(args)


if __name__ == "__main__":
    main()
