"""Bind the diagnostic static PC batch probe without the game or search engine."""

import ctypes as ct
from functools import cache

import numpy as np

from public_static_pc import MAX_LOCKS, MAX_ROWS, NODE_BUDGET
from retro_tile_order import placements


@cache
def tile_table():
    masks, units, offsets = [], [], [0]
    for height in range(1, MAX_ROWS + 1):
        by_first = placements(height)
        for cell in range(10 * MAX_ROWS):
            for mask, unit in by_first[cell] if cell < len(by_first) else ():
                masks.append(mask)
                units.append(unit)
            offsets.append(len(masks))
    return (
        np.array(offsets, np.uint32),
        np.array(masks, np.uint64),
        np.array(units, np.uint32),
    )


def pack(positions):
    count = len(positions)
    boards = np.asarray([p[0] for p in positions], np.uint16).reshape(count, 40)
    draws = np.zeros((count, MAX_LOCKS), np.uint8)
    known = np.empty(count, np.uint8)
    holds = np.empty(count, np.uint8)
    for i, (_, raw, hold) in enumerate(positions):
        known[i] = len(raw)
        draws[i, : len(raw)] = raw
        holds[i] = hold
    return boards, draws, known, holds


class StaticPCBatch:
    def __init__(self, library):
        native = ct.CDLL(str(library)).public_static_pc_batch
        native.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.uint16, ndim=2, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS"),
            ct.c_uint32,
            np.ctypeslib.ndpointer(dtype=np.uint32, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint32, ndim=1, flags="C_CONTIGUOUS"),
            ct.c_uint16,
            ct.c_int,
            np.ctypeslib.ndpointer(dtype=np.int8, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS"),
        ]
        native.restype = ct.c_int
        self.native = native
        self.table = tile_table()

    def probe(self, packed, *, budget=NODE_BUDGET, free=False):
        boards, draws, known, holds = packed
        count = len(boards)
        if (
            not 0 <= budget <= NODE_BUDGET
            or boards.shape != (count, 40)
            or draws.shape != (count, MAX_LOCKS)
            or holds.shape != (count,)
            or known.shape != (count,)
        ):
            raise ValueError("Invalid static PC batch inputs")
        status = np.empty(count, np.int8)
        nodes = np.empty(count, np.uint16)
        if self.native(
            boards, draws, known, holds, count, *self.table, budget, free, status, nodes
        ):
            raise ValueError("Invalid public piece supply")
        return status, nodes
