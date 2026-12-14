import argparse
from collections.abc import Sequence
from pathlib import Path

from qtris.cli._validation import FLOAT32_MAX, number, positive_int
from qtris.config import PretrainConfig

_DEFAULT_DATASET = Path("datasets/tetris_oracle_placement")


def main(argv: Sequence[str] | None = None) -> None:
    defaults = PretrainConfig()
    parser = argparse.ArgumentParser(prog="pretrain")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_DEFAULT_DATASET,
        help=f"Path to expert dataset (default: {_DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--val-dataset",
        type=Path,
        default=None,
        help="Path to a SEPARATE, frozen held-out dataset for "
        "validation top1/top3 (collect it once to its own path and NEVER merge it into "
        "--dataset). An in-dataset split is not valid here because warm-started runs "
        "have already trained on the whole training file. Omit to skip val reporting.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Checkpoint to resume/warm-start the policy from: a checkpoint directory "
        "(its latest is used) or a specific ckpt prefix (e.g. "
        "checkpoints/placement_pretrained_policy/ckpt-2335). Defaults to the save-dir "
        "latest. New checkpoints still save to the default dir.",
    )
    parser.add_argument("--num-epochs", type=positive_int, default=defaults.epochs)
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=defaults.batch_size,
        help="Per-step batch size. The candidate set is scored in one pass (encoder "
        "stays O(batch)), so this can go high (pass 256-512).",
    )
    # The float32 mask sentinel stays finite after scaling and contributes zero mass.
    parser.add_argument(
        "--policy-temp",
        type=number(4e-9, 8e27),
        default=1.0,
        help="Temperature applied to candidate scores when forming the "
        "policy target weights. Scores are raw search magnitude O(hundreds-thousands); "
        "lower sharpens the target onto the search's best move, higher flattens it toward "
        "the full distribution. Accepted range: [4e-9, 8e27].",
    )
    parser.add_argument(
        "--value-anchor",
        type=number(0, 1, inclusive=False, upper_inclusive=False),
        default=defaults.value_anchor_t,
        help="tanh output that the oracle score's 95th percentile maps "
        "to. The value label is tanh((score - median) / scale) with scale set from this, "
        "so lower leaves more headroom above the anchor and starts the pretrained head "
        "less confident. Must be in (0, 1).",
    )
    parser.add_argument(
        "--value-weight",
        type=number(0, FLOAT32_MAX),
        default=1.0,
        help="Weight on the value loss, which is normalized by the label "
        "variance (so it reads as fraction of variance unexplained and this weight stays "
        "comparable across recalibrations).",
    )
    parser.add_argument(
        "--weight-decay",
        type=number(0, FLOAT32_MAX),
        default=0.0,
        help="AdamW decoupled weight decay (0.0 = off, ~ plain Adam). "
        "Typical range 1e-3..1e-2.",
    )
    args = parser.parse_args(argv)
    try:
        args.dataset = args.dataset.resolve()
        if args.val_dataset is not None:
            args.val_dataset = args.val_dataset.resolve()
            if args.val_dataset == args.dataset or (
                args.dataset.exists()
                and args.val_dataset.exists()
                and args.dataset.samefile(args.val_dataset)
            ):
                parser.error(
                    "--val-dataset must be separate from the training dataset."
                )
    except (OSError, RuntimeError) as exc:
        parser.error(f"Cannot resolve dataset paths: {exc}")

    from qtris.pretraining.placement import main as run

    run(args)


if __name__ == "__main__":
    main()
