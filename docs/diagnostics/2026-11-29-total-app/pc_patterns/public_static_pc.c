#include <stddef.h>
#include <stdint.h>

enum { BOARD_ROWS = 40, BOARD_COLS = 10, MAX_ROWS = 6, MAX_DRAWS = 5 };
enum { CELLS = MAX_ROWS * BOARD_COLS, MEMO_SIZE = 1024, MAX_NODES = 512 };
enum { UNSUPPORTED = -2, LIMIT = -1, NO = 0, YES = 1 };

typedef struct {
    uint64_t gaps;
    uint32_t stock;
    uint32_t stamp;
} Miss;

typedef struct {
    const uint32_t *offsets;
    const uint64_t *placements;
    const uint32_t *units;
    uint32_t row_offset;
    uint32_t stamp;
    uint16_t limit;
    uint16_t nodes;
    Miss memo[MEMO_SIZE];
} Work;

static Miss *memo_slot(Work *work, uint64_t gaps, uint32_t stock) {
    uint64_t hash = gaps ^ ((uint64_t)stock * UINT64_C(0x9e3779b97f4a7c15));
    hash ^= hash >> 30;
    hash *= UINT64_C(0xbf58476d1ce4e5b9);
    size_t slot = (hash ^ (hash >> 29)) & (MEMO_SIZE - 1);
    while (work->memo[slot].stamp == work->stamp) {
        Miss *found = &work->memo[slot];
        if (found->gaps == gaps && found->stock == stock) return found;
        slot = (slot + 1) & (MEMO_SIZE - 1);
    }
    return &work->memo[slot];
}

static int cover(Work *work, uint64_t gaps, uint32_t stock) {
    if (!gaps) return YES;
    if (work->nodes == work->limit) return LIMIT;
    ++work->nodes;
    if (memo_slot(work, gaps, stock)->stamp == work->stamp) return NO;

    const uint32_t cell = work->row_offset + (uint32_t)__builtin_ctzll(gaps);
    const uint32_t end = work->offsets[cell + 1];
    for (uint32_t i = work->offsets[cell]; i < end; ++i) {
        const uint64_t tile = work->placements[i];
        const uint32_t piece_unit = work->units[i];
        if ((stock & (15u * piece_unit)) && ((gaps & tile) == tile)) {
            int found = cover(work, gaps ^ tile, stock - piece_unit);
            if (found != NO) return found;
        }
    }
    *memo_slot(work, gaps, stock) = (Miss){gaps, stock, work->stamp};
    return NO;
}

static int evaluate(Work *work, const uint16_t *board, const uint8_t *raw,
                    uint8_t known, uint8_t hold, int inventory_free) {
    for (size_t i = 0; i < BOARD_ROWS - MAX_ROWS; ++i) {
        if (board[i]) return UNSUPPORTED;
    }

    uint64_t filled = 0;
    unsigned volume = 0;
    unsigned height = 0;
    for (unsigned row = 0; row < MAX_ROWS; ++row) {
        const uint64_t mask = board[BOARD_ROWS - 1 - row];
        filled |= mask << (BOARD_COLS * row);
        volume += __builtin_popcountll(mask);
        if (mask) height = row + 1;
    }
    if (!volume) return UNSUPPORTED;

    for (unsigned locks = 1; locks <= known; ++locks) {
        unsigned cells = volume + 4 * locks;
        unsigned rows = cells / BOARD_COLS;
        if (cells % BOARD_COLS || rows < height || rows > MAX_ROWS) continue;
        work->row_offset = (rows - 1) * CELLS;
        uint32_t stock = UINT32_C(0x5555555);
        if (!inventory_free) {
            unsigned take = locks + (hold == 0 && known > locks);
            stock = hold ? 1u << (4 * (hold - 1)) : 0;
            for (unsigned i = 0; i < take; ++i) stock += 1u << (4 * (raw[i] - 1));
        }
        return cover(work, ((UINT64_C(1) << (BOARD_COLS * rows)) - 1) ^ filled, stock);
    }
    return UNSUPPORTED;
}

int public_static_pc_batch(const uint16_t *boards, const uint8_t *raw,
                           const uint8_t *known, const uint8_t *holds, uint32_t count,
                           const uint32_t *offsets, const uint64_t *placements,
                           const uint32_t *units, uint16_t limit, int inventory_free,
                           int8_t *status, uint16_t *nodes) {
    if (limit > MAX_NODES || count == UINT32_MAX) return -1;

    Work work = {.offsets = offsets, .placements = placements, .units = units,
                 .limit = limit};
    for (uint32_t i = 0; i < count; ++i) {
        if (known[i] > MAX_DRAWS || holds[i] > 7) return -1;
        const uint16_t *board = boards + (size_t)i * BOARD_ROWS;
        const uint8_t *draws = raw + (size_t)i * MAX_DRAWS;
        for (unsigned j = 0; j < known[i]; ++j) {
            if (draws[j] < 1 || draws[j] > 7) return -1;
        }

        work.stamp = i + 1;
        work.nodes = 0;
        status[i] = (int8_t)evaluate(&work, board, draws, known[i], holds[i], inventory_free);
        nodes[i] = work.nodes;
    }
    return 0;
}
