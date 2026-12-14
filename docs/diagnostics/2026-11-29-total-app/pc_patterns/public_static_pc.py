"""Check a bounded static rectangle cover using only known public pieces."""

from retro_tile_order import placements


MAX_ROWS = 6
MAX_LOCKS = 5
NODE_BUDGET = 512
FULL_ROW = (1 << 10) - 1
FREE_STOCK = 0x5555555
UNSUPPORTED = -2
LIMIT = -1
NO = 0
YES = 1


def rectangle(board, draws):
    stock = sum(row.bit_count() for row in board)
    if not stock:
        return None
    height = len(board) - next(i for i, row in enumerate(board) if row)
    for locks in range(1, min(MAX_LOCKS, draws) + 1):
        rows, residue = divmod(stock + 4 * locks, 10)
        if not residue and height <= rows <= MAX_ROWS:
            filled = sum(
                row << (10 * y) for y, row in enumerate(reversed(board[-rows:]))
            )
            return rows, locks, ((1 << (10 * rows)) - 1) ^ filled
    return None


def inventory(raw, hold, locks):
    if hold:
        pool = (*raw[:locks], hold)
    else:
        pool = raw[: locks + 1]
    return sum(1 << (4 * (piece - 1)) for piece in pool)


def covers_bounded(gaps, stock, rows, budget=NODE_BUDGET):
    by_first = placements(rows)
    failed = set()
    nodes = 0

    def visit(mask, pieces):
        nonlocal nodes
        if not mask:
            return YES
        if nodes == budget:
            return LIMIT
        nodes += 1
        state = mask, pieces
        if state in failed:
            return NO
        for tile, unit in by_first[(mask & -mask).bit_length() - 1]:
            if pieces & (15 * unit) and mask & tile == tile:
                found = visit(mask ^ tile, pieces - unit)
                if found != NO:
                    return found
        failed.add(state)
        return NO

    return visit(gaps, stock), nodes


def probe(board, raw, hold, budget=NODE_BUDGET, free=False):
    target = rectangle(board, len(raw))
    if target is None:
        return UNSUPPORTED, 0, None
    rows, locks, gaps = target
    stock = FREE_STOCK if free else inventory(raw, hold, locks)
    result, nodes = covers_bounded(gaps, stock, rows, budget)
    return result, nodes, (rows, locks)
