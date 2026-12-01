"""Load the scalar exact-cover helper with the same tetromino placements."""

import ctypes as c

from retro_tile_order import placements


def fast_cover(path):
    lib = c.CDLL(str(path.resolve()))
    low_mask = (1 << 64) - 1
    tiles = [item for group in placements(12) for item in group]
    low = (c.c_uint64 * len(tiles))(*(m & low_mask for m, _ in tiles))
    high = (c.c_uint64 * len(tiles))(*(m >> 64 for m, _ in tiles))
    units = (c.c_uint32 * len(tiles))(*(u for _, u in tiles))
    init, query = lib.arming_cover_init, lib.arming_cover
    init.argtypes = [c.POINTER(c.c_uint64)] * 2 + [c.POINTER(c.c_uint32), c.c_int]
    init.restype = c.c_int
    query.argtypes = [c.c_uint64, c.c_uint64, c.c_uint32]
    query.restype = c.c_int
    if not init(low, high, units, len(tiles)):
        raise ValueError("Native cover capacity does not contain the 12-row tiling")

    def covers(gaps, stock, height):
        if height > 12 or gaps >> 120 or stock >> 28:
            raise ValueError("Static cover exceeds the configured board or inventory")
        return bool(query(gaps & low_mask, gaps >> 64, stock))

    return covers
