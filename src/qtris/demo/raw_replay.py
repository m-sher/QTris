"""Load raw TETR.IO replay frames for display."""

import json
from pathlib import Path

_TEXT_LIMIT = 64


def _display_text(value: object) -> bool:
    return (
        isinstance(value, str) and 0 < len(value) <= _TEXT_LIMIT and value.isprintable()
    )


def _counter(value: object, field: str, minimum: int) -> int:
    if (
        type(value) is int or isinstance(value, float) and value.is_integer()
    ) and value >= minimum:
        return int(value)
    raise ValueError(f"{field} must be an integer >= {minimum}")


def _load_frame(raw: object) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("expected an object")
    board = raw.get("board")
    if not isinstance(board, list) or len(board) != 24:
        raise ValueError("board must have 24 rows")
    rows = []
    for row in board:
        if (
            not isinstance(row, list)
            or len(row) != 10
            or any(type(cell) not in (int, float) or cell not in (0, 1) for cell in row)
        ):
            raise ValueError("each board row must contain 10 numeric occupancy cells")
        rows.append("".join("8" if cell else "0" for cell in row))

    pieces = raw.get("pieces")
    if (
        not isinstance(pieces, list)
        or len(pieces) < 7
        or any(type(piece) is not int or not 0 <= piece <= 7 for piece in pieces[:7])
    ):
        raise ValueError("pieces must begin with seven integer IDs from 0 to 7")
    counters = raw.get("b2b_combo_garbage")
    if not isinstance(counters, list) or len(counters) != 3:
        raise ValueError("b2b_combo_garbage must contain bank, combo, and pending")

    frame = {
        "rows": rows,
        "pieces": pieces[:7],
        "bank": _counter(counters[0], "bank", -1),
        "combo": _counter(counters[1], "combo", -1),
        "pending": _counter(counters[2], "pending", 0),
    }
    for name in ("game", "round"):
        value = raw.get(name)
        if value is not None and type(value) is not int:
            raise ValueError(f"{name} must be an integer or null")
        frame[name] = value
    if "used" in raw:
        used = raw["used"]
        if used is not None and type(used) is not bool:
            raise ValueError("used must be a boolean or null")
        frame["used"] = used

    keys = raw.get("key_sequence")
    if keys is not None and (
        not isinstance(keys, list)
        or any(type(key) is not int or not 0 <= key <= 11 for key in keys)
    ):
        raise ValueError("key_sequence must contain integer codes from 0 to 11")
    converted = raw.get("converted_keys")
    if converted is not None and (
        not isinstance(converted, list)
        or len(converted) > _TEXT_LIMIT
        or not all(map(_display_text, converted))
    ):
        raise ValueError(
            "converted_keys must contain at most 64 short printable strings"
        )
    frame["key_sequence"] = keys
    frame["converted_keys"] = converted
    return frame


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON value {value}")


def load_raw_replay(path: Path) -> tuple[str | None, list[dict]]:
    """Read a raw TETR.IO log and normalize its frames in file order."""
    with path.open(encoding="utf-8-sig") as source:
        try:
            data = json.load(source, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid replay JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Replay must be an object")
    mode = data.get("mode")
    if mode is not None and not _display_text(mode):
        raise ValueError("Replay mode must be a short printable string or null")
    raw_frames = data.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError("Replay must contain a nonempty frames list")

    frames = []
    for index, raw in enumerate(raw_frames):
        try:
            frames.append(_load_frame(raw))
        except ValueError as exc:
            raise ValueError(f"Frame {index}: {exc}") from exc
    return mode, frames
