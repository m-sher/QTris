import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from qtris.cli._validation import nonnegative_int, positive_int

_DEFAULT_OUTPUT = Path("datasets/tetris_oracle_placement")


def _parser(argv: Sequence[str] | None) -> argparse.ArgumentParser:
    selector = argparse.ArgumentParser(
        prog="datagen", add_help=False, allow_abbrev=False
    )
    workflow = selector.add_mutually_exclusive_group()
    workflow.add_argument(
        "--dagger",
        action="store_true",
        help="Roll out a policy and relabel with the oracle.",
    )
    workflow.add_argument(
        "--label-states", type=Path, help="Label and consume saved state shards."
    )
    selected, _ = selector.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        prog="datagen", parents=[selector], allow_abbrev=False
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=f"Dataset path (default: {_DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Emit log lines in place of the progress bar.",
    )
    if selected.label_states is not None:
        parser.add_argument(
            "--save-every",
            type=positive_int,
            default=1,
            help="Label this many shards per write before deleting them (default 1).",
        )
    else:
        parser.add_argument(
            "--num-steps",
            type=positive_int,
            default=200_000,
            help="Number of env steps to collect.",
        )
        seed = 10_000_000 if selected.dagger else 0
        parser.add_argument(
            "--seed",
            type=nonnegative_int,
            default=seed,
            help=f"Seed offset (default {seed}).",
        )
        if selected.dagger:
            parser.add_argument(
                "--checkpoint",
                type=Path,
                required=True,
                help="Policy checkpoint directory.",
            )
    return parser


def _overlaps(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


def _validate_output(
    parser: argparse.ArgumentParser, source: Path, output: Path
) -> None:
    try:
        source_paths = (Path(os.path.abspath(source)), source.resolve())
        for target in (output, Path(f"{output}.tmp")):
            target_paths = (Path(os.path.abspath(target)), target.resolve())
            if any(_overlaps(a, b) for a in source_paths for b in target_paths):
                parser.error("Input must not overlap the output or its .tmp path.")
    except (OSError, RuntimeError) as exc:
        parser.error(f"Cannot resolve input and dataset paths: {exc}")


def main(argv: Sequence[str] | None = None) -> int | None:
    parser = _parser(argv)
    args = parser.parse_args(argv)
    if args.label_states is not None:
        _validate_output(parser, args.label_states, args.output)
        from qtris.data.dagger import main_label as run
    elif args.dagger:
        _validate_output(parser, args.checkpoint, args.output)
        from qtris.data.dagger import main as run
    else:
        from qtris.data.gen_placement import main as run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
