#include <stddef.h>
#include <stdint.h>

static const uint64_t FLOOR = UINT64_C(1023) << 30;
static const uint64_t LEFT = UINT64_C(1) | (UINT64_C(1) << 10) |
    (UINT64_C(1) << 20) | (UINT64_C(1) << 30);
static const uint64_t RIGHT = (UINT64_C(1) << 9) | (UINT64_C(1) << 19) |
    (UINT64_C(1) << 29) | (UINT64_C(1) << 39);

int single_burst_grounded(uint64_t board) {
    uint64_t reached = board & FLOOR;
    for (;;) {
        uint64_t step = ((reached & ~LEFT) >> 1) | ((reached & ~RIGHT) << 1) |
            (reached >> 10) | (reached << 10);
        uint64_t following = reached | (step & board);
        if (following == reached) return reached == board;
        reached = following;
    }
}

size_t single_burst_predecessors(
    const uint64_t *boards, size_t n_boards,
    const uint64_t *tiles, size_t n_tiles,
    uint64_t (*covers)(uint64_t),
    uint64_t *output
) {
    size_t cursor = 0;
    for (size_t i = 0; i < n_boards; ++i) {
        uint64_t board = boards[i];
        for (size_t j = 0; j < n_tiles; ++j) {
            uint64_t tile = tiles[j];
            if ((board & tile) != tile) continue;
            uint64_t before = board ^ tile;
            if (single_burst_grounded(before) && covers(before)) {
                output[cursor++] = before;
            }
        }
    }
    return cursor;
}
