"""Choose an exact chain spend when the public forecast and geometry qualify."""

from time import perf_counter


def surge_root(position):
    return (
        position.coverage_complete
        and position.features.known.all()
        and position.observation.b2b >= 4
        and not position.observation.pending
        and position.pending_packets == ()
    )


def _height(board):
    occupied = board.any(axis=1)
    return len(occupied) - int(occupied.argmax()) if occupied.any() else 0


def surge_choice(position, chosen, h24, count_holes, deadline):
    """Return the lowest safe spend satisfying the frozen public rule."""
    if (
        not 0.40 <= h24 <= 1.0
        or not chosen.is_keep
        or chosen.possibly_dies
        or not surge_root(position)
    ):
        return None
    deadline = min(deadline, perf_counter() + 0.001)
    if perf_counter() >= deadline:
        return None
    bank = position.observation.b2b
    min_keep_height = _height(chosen.pre_push_board)
    chosen_holes = count_holes(chosen.pre_push_board)
    best, best_key = None, None
    for candidate in position.candidates:
        if perf_counter() >= deadline:
            return None
        if candidate.possibly_dies:
            continue
        if candidate.is_keep:
            min_keep_height = min(min_keep_height, _height(candidate.pre_push_board))
        elif (
            candidate.breaks
            and candidate.b2b_bounds == (-1, -1)
            and bank <= candidate.attack_bounds[0] == candidate.attack_bounds[1]
        ):
            height = _height(candidate.pre_push_board)
            if height <= min_keep_height - 2:
                holes = count_holes(candidate.pre_push_board)
                key = height, holes, len(candidate.keys), candidate.keys
                if holes <= chosen_holes and (best_key is None or key < best_key):
                    best, best_key = candidate, key
    if (
        best_key is not None
        and best_key[0] <= min_keep_height - 2
        and perf_counter() < deadline
    ):
        return best
    return None
