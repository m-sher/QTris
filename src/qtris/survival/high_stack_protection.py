"""Screen large avoidable increases in enclosed cells at high public roots."""

from time import perf_counter

import numpy as np


MIN_HEIGHT = 17
NEW_HOLES = 8


def stack_height(board):
    occupied = np.flatnonzero(np.any(board, axis=1))
    return board.shape[0] - int(occupied[0]) if len(occupied) else 0


def excluded_actions(position, count_holes, deadline):
    """Return only exclusions supported by an exact preserving replacement."""
    observation = position.observation
    if (
        observation.b2b < 4
        or observation.pending
        or not position.coverage_complete
        or not position.features.known.all()
        or stack_height(position.features.board) < MIN_HEIGHT
        or perf_counter() >= deadline
    ):
        return ()
    before = count_holes(position.features.board)
    safer = []
    dangerous = []
    for candidate in position.candidates:
        if perf_counter() >= deadline:
            return ()
        if not candidate.is_keep or candidate.possibly_dies:
            continue
        if (
            not candidate.after.known.all()
            or candidate.attack_bounds[0] != candidate.attack_bounds[1]
            or candidate.b2b_bounds[0] != candidate.b2b_bounds[1]
        ):
            return ()
        holes = count_holes(candidate.after.board)
        if holes <= before or holes >= before + NEW_HOLES:
            row = (
                stack_height(candidate.after.board),
                candidate.attack_bounds[0],
                candidate.b2b_bounds[0],
            )
            if holes <= before:
                safer.append(row)
            else:
                dangerous.append((candidate.keys, *row))
    excluded = tuple(
        keys
        for keys, peak, attack, bank in dangerous
        if any(h <= peak and a >= attack and b >= bank for h, a, b in safer)
    )
    return excluded if perf_counter() < deadline else ()
