import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from qtris.cli._validation import (
    integer,
    leaves_per_round,
    nonnegative_int,
    nonnegative_number,
    number,
    positive_int,
    positive_number,
    probability,
)
from qtris.config import TRAINING_CHECKPOINT_DIR


def _add_duel_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-game-steps",
        type=positive_int,
        default=512,
        help="hard per-game placement cap; a game still alive at the "
        "cap is flushed as a draw.",
    )
    parser.add_argument(
        "--max-pool-size",
        type=positive_int,
        default=30,
        help="max opponent-pool snapshots kept on disk (gen_0 pinned).",
    )
    parser.add_argument(
        "--pool-interval",
        type=positive_int,
        default=10,
        help="generations between gated opponent-pool snapshots.",
    )
    parser.add_argument(
        "--pool-wr-gate",
        type=probability,
        default=0.55,
        help="decisive-WR EMA the learner must beat to add a snapshot.",
    )
    parser.add_argument(
        "--eval-interval",
        type=positive_int,
        default=20,
        help="generations between win_rate_vs_ref evals (vs frozen gen_0).",
    )
    parser.add_argument(
        "--eval-games",
        type=positive_int,
        default=32,
        help="games per win_rate_vs_ref eval.",
    )
    parser.add_argument(
        "--n-step",
        type=positive_int,
        default=14,
        help="credited-attack target horizon before learner bootstrap.",
    )
    parser.add_argument(
        "--q-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="rank PUCT on per-tree min-max normalised Q (MuZero style); "
        "--no-q-norm ranks on raw return units.",
    )
    parser.add_argument(
        "--save-states",
        default=None,
        help="dir to dump per-generation state shards (both players) for "
        "offline oracle relabeling via `datagen --label-states`.",
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help=(
            "Start in an empty directory. Attack/risk checkpoints "
            "retain both critics. Pretrained weights set only encoder and policy."
        ),
    )
    parser.add_argument(
        "--risk-threshold",
        type=probability,
        default=0.10,
        help="maximum safe 24-placement own-death probability.",
    )
    parser.add_argument(
        "--risk-coef",
        type=nonnegative_number,
        default=1.0,
        help="masked death-hazard loss coefficient.",
    )


def _add_solo_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--w-death",
        type=nonnegative_number,
        default=100.0,
        help="single-player terminal-edge death penalty in raw attack units.",
    )
    parser.add_argument(
        "--gae-lambda",
        type=probability,
        default=1.0,
        help="lambda for the value-target return (1.0 = MC return + horizon bootstrap).",
    )
    parser.add_argument(
        "--garbage-traces",
        type=str,
        default=None,
        help="trace-replay garbage: dir of tier subdirs of .npy attack streams "
        "(sorted tier name = difficulty). Replaces the chance sweep when set.",
    )
    parser.add_argument(
        "--trace-free-envs",
        type=nonnegative_int,
        default=None,
        help="number of garbage-free envs when --garbage-traces is set (default 2).",
    )
    parser.add_argument(
        "--trace-harvest-cap",
        type=nonnegative_int,
        default=None,
        help="max files kept in the rolling 99_recent harvest tier (default 256).",
    )
    parser.add_argument(
        "--return-scale",
        type=positive_number,
        default=None,
        help="Set the return scale and skip the initial seeding rollout.",
    )
    parser.add_argument(
        "--no-harvest",
        action="store_true",
        help="trace mode: don't write this run's attacks into 99_recent and don't "
        "rescan the library (static pools for the whole run).",
    )
    parser.add_argument(
        "--trace-tiers",
        default=None,
        help="comma-separated tier subdirs to load from --garbage-traces (default: all).",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="trace mode: feedback difficulty curriculum (ramp trace tiers toward a deaths "
        "deadband) instead of the fixed even tier split.",
    )
    parser.add_argument(
        "--curriculum-start",
        type=nonnegative_number,
        default=None,
        help="--curriculum: starting difficulty index (0 = weakest tier; pass the last value "
        "when resuming a chained run).",
    )
    parser.add_argument(
        "--garbage-chance-min",
        type=probability,
        default=None,
        help="per-step garbage probability of game 0 (swept up to max).",
    )
    parser.add_argument(
        "--garbage-chance-max",
        type=probability,
        default=None,
        help="per-step garbage probability of the last game.",
    )
    parser.add_argument(
        "--garbage-rows-min",
        type=nonnegative_int,
        default=None,
        help="min garbage rows per spawn.",
    )
    parser.add_argument(
        "--garbage-rows-max",
        type=nonnegative_int,
        default=None,
        help="max garbage rows per spawn.",
    )


def _parser(argv: Sequence[str] | None) -> argparse.ArgumentParser:
    selector = argparse.ArgumentParser(prog="train", add_help=False, allow_abbrev=False)
    selector.add_argument(
        "--mode",
        choices=["single", "1v1"],
        default="1v1",
        help="Training mode (default: 1v1).",
    )
    selected, _ = selector.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        prog="train",
        parents=[selector],
        allow_abbrev=False,
        epilog="Use --mode single --help or --mode 1v1 --help for each mode.",
    )
    parser.add_argument("--num-generations", type=positive_int, default=1_000_000)
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="mirror the TensorBoard run to wandb (sync_tensorboard).",
    )
    parser.add_argument(
        "--num-games",
        type=positive_int,
        default=16,
        help="concurrent self-play games (net batch size).",
    )
    parser.add_argument(
        "--horizon",
        type=positive_int,
        default=64,
        help="moves collected per game per generation.",
    )
    parser.add_argument(
        "--num-simulations",
        type=nonnegative_int,
        default=256,
        help="MCTS simulations per move.",
    )
    parser.add_argument(
        "--c-puct",
        type=nonnegative_number,
        default=1.5,
        help="PUCT exploration constant.",
    )
    parser.add_argument(
        "--leaves-per-round",
        type=leaves_per_round,
        default=8,
        help="Leaves per tree per network call (default 8, sequential at 1).",
    )
    parser.add_argument(
        "--vloss",
        type=nonnegative_number,
        default=1.0,
        help="virtual-loss magnitude (scaled-Q units).",
    )
    parser.add_argument(
        "--dirichlet-alpha",
        type=positive_number,
        default=0.3,
        help="root Dirichlet noise concentration.",
    )
    parser.add_argument(
        "--dirichlet-eps",
        type=probability,
        default=0.25,
        help="root Dirichlet noise mix weight.",
    )
    parser.add_argument(
        "--gamma",
        type=number(0, 1, inclusive=False),
        default=None,
        help="MCTS and return discount (single: 0.99; 1v1: 0.97).",
    )
    parser.add_argument(
        "--temp-moves",
        type=nonnegative_int,
        default=12,
        help="opening moves sampled at temperature 1 before greedy.",
    )
    parser.add_argument(
        "--batch-size", type=positive_int, default=512, help="training minibatch size."
    )
    parser.add_argument(
        "--num-epochs",
        type=positive_int,
        default=4,
        help="optimization epochs over each self-play buffer.",
    )
    parser.add_argument(
        "--value-coef",
        type=nonnegative_number,
        default=1.0,
        help="value-loss weight in the AZ loss.",
    )
    parser.add_argument(
        "--learning-rate",
        type=positive_number,
        default=3e-4,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--replay-capacity",
        type=positive_int,
        default=8_000,
        help="max positions kept in the multi-generation replay buffer.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=f"1v1 defaults to {TRAINING_CHECKPOINT_DIR}; single-player training "
        "requires an explicit directory. Existing current-format checkpoints resume.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="suffix for the TensorBoard run dir.",
    )
    parser.add_argument(
        "--seed",
        type=integer(0, 2**32 - 1),
        default=None,
        help="seed the RNG (Dirichlet noise, temperature sampling).",
    )
    if selected.mode == "1v1":
        _add_duel_options(parser)
    else:
        _add_solo_options(parser)
    return parser


def _validate_solo(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not args.checkpoint_dir:
        parser.error("--mode single requires --checkpoint-dir.")
    if (
        args.return_scale is not None
        and (Path(args.checkpoint_dir) / "checkpoint").is_file()
    ):
        parser.error("--return-scale requires a fresh training destination.")

    if args.curriculum_start is not None and not args.curriculum:
        parser.error("--curriculum-start requires --curriculum.")
    if args.trace_harvest_cap is not None and args.no_harvest:
        parser.error("--trace-harvest-cap conflicts with --no-harvest.")
    chance_options = (
        args.garbage_chance_min,
        args.garbage_chance_max,
        args.garbage_rows_min,
        args.garbage_rows_max,
    )
    if args.garbage_traces is not None:
        if not args.garbage_traces:
            parser.error("--garbage-traces requires a directory path.")
        if any(value is not None for value in chance_options):
            parser.error("Random garbage options conflict with --garbage-traces.")
        if args.trace_free_envs is not None and args.trace_free_envs > args.num_games:
            parser.error("--trace-free-envs cannot exceed --num-games.")
    elif (
        args.trace_free_envs is not None
        or args.trace_harvest_cap is not None
        or args.trace_tiers is not None
        or args.no_harvest
        or args.curriculum
    ):
        parser.error("Trace options and --curriculum require --garbage-traces.")

    if args.trace_tiers is not None:
        tiers = [tier.strip() for tier in args.trace_tiers.split(",")]
        if not all(tiers) or len(set(tiers)) != len(tiers):
            parser.error(
                "--trace-tiers requires distinct, nonempty comma-separated tier names."
            )
        args.trace_tiers = ",".join(tiers)

    defaults = {
        "trace_free_envs": 2,
        "trace_harvest_cap": 256,
        "curriculum_start": 0.0,
        "garbage_chance_min": 0.0,
        "garbage_chance_max": 0.2,
        "garbage_rows_min": 1,
        "garbage_rows_max": 4,
    }
    for name, default in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.curriculum and args.trace_free_envs >= args.num_games:
        parser.error("--curriculum requires at least one trace-fed environment.")
    if args.garbage_chance_min > args.garbage_chance_max:
        parser.error("--garbage-chance-min cannot exceed --garbage-chance-max.")
    if args.garbage_rows_min > args.garbage_rows_max:
        parser.error("--garbage-rows-min cannot exceed --garbage-rows-max.")


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser(argv)
    args = parser.parse_args(argv)
    if args.mode == "1v1":
        args.checkpoint_dir = args.checkpoint_dir or TRAINING_CHECKPOINT_DIR
        if args.init_checkpoint == "":
            parser.error("--init-checkpoint requires a checkpoint path.")
        from qtris.training._1v1_placement_az import main as run
    else:
        _validate_solo(args, parser)
        from qtris.training.placement_az import main as run

    import tf_agents

    tf_agents.system.multiprocessing.handle_main(
        lambda _argv: run(args),
        argv=[sys.argv[0]],
    )


if __name__ == "__main__":
    main()
