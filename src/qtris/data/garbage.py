"""Select NumPy attack traces for the solo demos."""

from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


def _usable_traces(folder: Path) -> tuple[Path, ...]:
    traces = []
    for path in sorted(folder.iterdir()):
        if path.suffix != ".npy" or not path.is_file():
            continue
        try:
            trace = open_memmap(path, mode="r")
        except (OSError, ValueError, TypeError, EOFError, OverflowError) as exc:
            raise ValueError(f"Cannot read attack trace {path}: {exc}") from exc
        if (
            trace.ndim != 1
            or trace.dtype.kind not in "iuf"
            or not np.isfinite(trace).all()
        ):
            raise ValueError(
                f"Expected a finite 1-D real numeric attack trace in {path}"
            )
        if trace.size:
            traces.append(path)
    return tuple(traces)


def resolve_traces(directory: str | Path, tier: str | None = None) -> tuple[Path, ...]:
    """Return sorted trace paths from the first usable folder."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(
            f"Trace directory does not exist or is not a directory: {root}"
        )

    if tier is not None:
        if tier in {"", ".", ".."} or Path(tier).name != tier:
            raise ValueError(
                f"Trace tier must name an immediate child of {root}: {tier!r}"
            )
        folder = root / tier
        if not folder.is_dir():
            raise ValueError(
                f"Trace tier does not exist or is not a directory: {folder}"
            )
        traces = _usable_traces(folder)
        if not traces:
            raise ValueError(f"No nonempty attack traces in {folder}")
        return traces

    if traces := _usable_traces(root):
        return traces
    for folder in sorted(
        (path for path in root.iterdir() if path.is_dir()), reverse=True
    ):
        if traces := _usable_traces(folder):
            return traces
    raise ValueError(f"No nonempty attack traces in {root} or its immediate tiers")
