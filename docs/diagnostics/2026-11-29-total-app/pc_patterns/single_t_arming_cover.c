#include <stdint.h>
#include <string.h>

typedef __uint128_t Cells;

enum { CELLS = 120, MAX_TILES = 2000, MAX_PER_CELL = 96, HASH_BITS = 19 };

typedef struct {
    Cells cells;
    uint32_t unit;
} Tile;

typedef struct {
    uint64_t low, high;
    uint32_t stock;
    uint8_t result;
} Entry;

static Tile tiles[MAX_TILES];
static uint16_t incident[CELLS][MAX_PER_CELL];
static int widths[CELLS];
static Entry memo[1 << HASH_BITS];

static inline int first(Cells bits) {
    uint64_t lo = (uint64_t) bits;
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((uint64_t) (bits >> 64));
}

int arming_cover_init(const uint64_t* low, const uint64_t* high,
                      const uint32_t* units, int n) {
    if (n > MAX_TILES || n < 1) return 0;
    memset(widths, 0, sizeof(widths));
    memset(memo, 0, sizeof(memo));
    for (int i = 0; i < n; i++) {
        Cells cells = ((Cells) high[i] << 64) | low[i];
        tiles[i] = (Tile) {cells, units[i]};
        while (cells) {
            int bit = first(cells);
            cells &= cells - 1;
            if (bit >= CELLS || widths[bit] >= MAX_PER_CELL) return 0;
            incident[bit][widths[bit]++] = i;
        }
    }
    return 1;
}

static inline uint64_t hash(uint64_t a, uint64_t b, uint32_t stock) {
    uint64_t x = a ^ (b * UINT64_C(0x9e3779b97f4a7c15)) ^ ((uint64_t) stock << 17);
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static int cover(Cells gap, uint32_t stock) {
    if (!gap) return 1;
    uint64_t lo = (uint64_t) gap, hi = (uint64_t) (gap >> 64);
    Entry* slot = &memo[hash(lo, hi, stock) & ((1 << HASH_BITS) - 1)];
    if (slot->result && slot->low == lo && slot->high == hi && slot->stock == stock)
        return slot->result == 2;

    int selected[MAX_PER_CELL], size = MAX_PER_CELL + 1, found = 0;
    for (Cells left = gap; left; left &= left - 1) {
        int bit = first(left), n = 0, possible[MAX_PER_CELL];
        for (int i = 0; i < widths[bit] && n < size; i++) {
            int id = incident[bit][i];
            Tile t = tiles[id];
            if ((stock & (15 * t.unit)) && (t.cells & gap) == t.cells)
                possible[n++] = id;
        }
        if (!n) {
            size = 0;
            break;
        }
        if (n < size) {
            memcpy(selected, possible, n * sizeof(int));
            size = n;
        }
    }
    for (int i = 0; i < size && !found; i++) {
        Tile t = tiles[selected[i]];
        found = cover(gap ^ t.cells, stock - t.unit);
    }
    *slot = (Entry) {lo, hi, stock, found ? 2 : 1};
    return found;
}

int arming_cover(uint64_t low, uint64_t high, uint32_t stock) {
    return cover(((Cells) high << 64) | low, stock);
}
