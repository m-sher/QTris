#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t *first, *second;
    uint64_t mask;
    int height;
} FoldedTerminal;

static FoldedTerminal terminal_filters[4];
static uint64_t public_words[4][8][8][8][8];

static uint64_t rotate_word(uint64_t x, unsigned amount) {
    return (x << amount) | (x >> ((64 - amount) & 63));
}

static uint64_t terminal_hash(uint64_t key) {
    key ^= key >> 30;
    key *= UINT64_C(0xbf58476d1ce4e5b9);
    key ^= key >> 27;
    key *= UINT64_C(0x94d049bb133111eb);
    return key ^ (key >> 31);
}

static uint64_t visible_words(int depth, int active, int hold, int next, int last) {
    uint64_t mask = 0;
    for (int switches = 0; switches < (1 << depth); ++switches) {
        int current = active, hand = hold, value = 0, weight = 1;
        for (int d = 0; d < depth; ++d) {
            int use_hold = (switches >> d) & 1;
            value += ((use_hold ? hand : current) - 1) * weight;
            if (use_hold) hand = current;
            current = d ? last : next;
            weight *= 7;
        }
        mask |= UINT64_C(1) << (value & 63);
    }
    return mask;
}

static void terminal_visible_init(int depth) {
    for (int a = 1; a <= 7; ++a)
        for (int h = 1; h <= 7; ++h)
            for (int n = 0; n <= 7; ++n)
                for (int l = 0; l <= 7; ++l)
                    if ((depth < 2 || n) && (depth < 3 || l))
                        public_words[depth][a][h][n][l] = visible_words(depth, a, h, n, l);
}

/* Entries are only ORed into both buckets; a collision retains extra search. */
int terminal_fold_set(int depth, int height, int bits, size_t count,
                      const uint64_t *boards, const uint8_t *words) {
    if (depth < 1 || depth > 3 || height < 1 || height > 6 || bits < 1 || bits > 26)
        return -1;
    const size_t slots = (size_t)1 << bits;
    FoldedTerminal *index = &terminal_filters[depth];
    if (index->first) return -1;
    uint64_t *data = calloc(slots * 2, sizeof(uint64_t));
    if (!data) return -1;
    *index = (FoldedTerminal){data, data + slots, slots - 1, height};
    const int widths[] = {0, 1, 7, 43};
    int width = widths[depth];
    for (size_t i = 0; i < count; ++i) {
        uint64_t word = 0;
        for (int b = 0; b < width; ++b)
            word |= (uint64_t)words[i * width + b] << ((b & 7) * 8);
        uint64_t hash = terminal_hash(boards[i]);
        index->first[hash & index->mask] |= rotate_word(word, (hash >> 24) & 63);
        index->second[(hash >> 32) & index->mask] |= rotate_word(word, (hash >> 56) & 63);
    }
    terminal_visible_init(depth);
    return 0;
}

int terminal_fold_map(int depth, int height, int bits, uint64_t *table) {
    if (depth != 3 || height < 4 || height > 6 || bits < 1 || bits > 26 ||
        !table || terminal_filters[depth].first) return -1;
    size_t slots = (size_t)1 << bits;
    terminal_filters[depth] = (FoldedTerminal){table, table + slots, slots - 1, height};
    terminal_visible_init(depth);
    return 0;
}

static bool terminal_possible(const uint16_t *board, int active, int hand,
                              int cells, int left, const int32_t *preview) {
    if (left > 3 || !hand) return true;
    const FoldedTerminal *index = &terminal_filters[left];
    if (!index->first || cells + 4 * left > BOARD_COLS * index->height) return true;
    uint64_t mask = 0;
    for (int i = 0; i < index->height; ++i) {
        int row = board[BOARD_ROWS - 1 - i];
        if (row == 1023) return true;
        if (!row) {
            for (int j = 0; j < BOARD_ROWS - 1 - i; ++j)
                if (board[j]) return true;
            break;
        }
        mask |= (uint64_t)row << (10 * i);
    }
    uint64_t hash = terminal_hash(mask);
    uint64_t word = public_words[left][active][hand][left > 1 ? preview[0] : 0][left > 2 ? preview[1] : 0];
    uint64_t a = index->first[hash & index->mask];
    uint64_t b = index->second[(hash >> 32) & index->mask];
    a = rotate_word(a, (-(hash >> 24)) & 63);
    b = rotate_word(b, (-(hash >> 56)) & 63);
    return (word & a & b) != 0;
}
