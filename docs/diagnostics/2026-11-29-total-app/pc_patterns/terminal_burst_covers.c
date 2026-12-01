#include <stddef.h>
#include <stdint.h>

enum { MEMO_SIZE = 1 << 21 };

typedef struct {
    uint64_t mask;
    uint64_t count;
} Entry;

static Entry memo[MEMO_SIZE];
static const uint32_t *offsets;
static const uint64_t *tiles;
static const uint32_t *units;

void cover_catalog(const uint32_t *starts, const uint64_t *masks,
                   const uint32_t *increments) {
    offsets = starts;
    tiles = masks;
    units = increments;
}

uint64_t geometric_covers(uint64_t mask) {
    if (!mask) return 1;
    uint64_t hash = (mask ^ (mask >> 23)) * UINT64_C(0xbf58476d1ce4e5b9);
    Entry *entry = &memo[(hash ^ (hash >> 33)) & (MEMO_SIZE - 1)];
    if (entry->mask == mask) return entry->count;
    unsigned cell = __builtin_ctzll(mask);
    uint64_t count = 0;
    for (uint32_t i = offsets[cell]; i < offsets[cell + 1]; ++i) {
        uint64_t tile = tiles[i];
        if ((mask & tile) == tile) count += geometric_covers(mask ^ tile);
    }
    *entry = (Entry){mask, count};
    return count;
}

static uint32_t *emit(uint64_t mask, uint32_t stock, uint32_t *out) {
    if (!mask) {
        *out++ = stock;
        return out;
    }
    unsigned cell = __builtin_ctzll(mask);
    for (uint32_t i = offsets[cell]; i < offsets[cell + 1]; ++i) {
        uint64_t tile = tiles[i];
        if ((mask & tile) == tile && geometric_covers(mask ^ tile)) {
            out = emit(mask ^ tile, stock + units[i], out);
        }
    }
    return out;
}

size_t covered_stocks(uint64_t mask, uint32_t *out) {
    return (size_t)(emit(mask, 0, out) - out);
}
