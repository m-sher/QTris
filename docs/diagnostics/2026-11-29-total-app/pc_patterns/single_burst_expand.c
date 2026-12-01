#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lock_paths.h"

enum { ROWS = 40, COLS = 10, ROTS = 4, CAP = ROWS * COLS * ROTS * 4 };

typedef int (*FindPaths)(
    const uint16_t *, int, int, int, bool, bool, int, LockPath *
);

static bool contains(const uint64_t *set, size_t n, uint64_t value) {
    size_t low = 0, high = n;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (set[mid] < value) low = mid + 1;
        else high = mid;
    }
    return low < n && set[low] == value;
}

static uint64_t encode(const LockPath *path) {
    uint64_t word = (uint64_t)path->length << 60;
    for (int j = 0; j < path->length; ++j) {
        word |= (uint64_t)path->keys[j] << (56 - 4 * j);
    }
    return word;
}

int64_t single_burst_expand(
    const uint64_t *origins, size_t count,
    const uint64_t *targets, size_t destinations,
    const uint64_t *tiles, const uint32_t *tile_offsets,
    const uint64_t *poses, FindPaths find,
    uint64_t *output, size_t capacity, uint64_t *examined
) {
    LockPath paths[CAP];
    uint64_t boards[CAP], keys[CAP];
    size_t written = 0;
    *examined = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t before = origins[i];
        uint16_t board[ROWS] = {0};
        for (int y = 0; y < 4; ++y) board[36 + y] = (before >> (10 * y)) & 1023;
        for (int piece = 1; piece <= 7; ++piece) {
            bool candidate = false;
            for (uint32_t j = tile_offsets[piece - 1]; j < tile_offsets[piece]; ++j) {
                uint64_t tile = tiles[j];
                if (!(before & tile) && contains(targets, destinations, before | tile)) {
                    candidate = true;
                    break;
                }
            }
            if (!candidate) continue;

            ++*examined;
            int found = 0;
            for (int direct = 0; direct <= 1; ++direct) {
                const int n = find(board, piece, 17, 3, false, direct, CAP, paths);
                if (n < 0) return -1;
                for (int j = 0; j < n; ++j) {
                    const LockPath *path = &paths[j];
                    const size_t k = (((piece * ROTS + path->rotation) * ROWS +
                        path->landing_row) * COLS + path->norm_col);
                    const uint64_t tile = poses[k];
                    if (!tile || (before & tile)) continue;
                    const uint64_t after = before | tile;
                    if (!contains(targets, destinations, after)) continue;
                    const uint64_t code = encode(path);
                    int slot = 0;
                    while (slot < found && boards[slot] != after) ++slot;
                    if (slot < found) {
                        if (code < keys[slot]) keys[slot] = code;
                    } else {
                        if (found == CAP) return -1;
                        boards[found] = after;
                        keys[found++] = code;
                    }
                }
            }
            if (written + (size_t)found > capacity) return -2;
            for (int j = 0; j < found; ++j) {
                output[4 * written] = before;
                output[4 * written + 1] = boards[j];
                output[4 * written + 2] = piece;
                output[4 * written + 3] = keys[j];
                ++written;
            }
        }
    }
    return (int64_t)written;
}
