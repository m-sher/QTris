#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint64_t *boards;
    const uint8_t *words;
    size_t count;
    int height, width;
} TerminalIndex;

static TerminalIndex terminal_layers[4];

/* The caller installs immutable, process-lifetime arrays before issuing queries. */
void terminal_index_set(int depth, int height, size_t count,
                        const uint64_t *boards, const uint8_t *words) {
    static const int widths[] = {0, 1, 7, 43};
    if (depth >= 1 && depth <= 3 && height >= 1 && height <= 6)
        terminal_layers[depth] = (TerminalIndex){boards, words, count, height, widths[depth]};
}

static bool terminal_word(const uint8_t *bits, const int32_t *preview, int hand,
                          int left, int active, int word, int power) {
    for (int swap = 0; swap <= (active != hand); ++swap) {
        int placed = swap ? hand : active;
        int code = word + (placed - 1) * power;
        if (left == 1) {
            if ((bits[code / 8] >> (code % 8)) & 1) return true;
        } else if (terminal_word(bits, preview + 1, swap ? active : hand,
                                 left - 1, preview[0], code, power * 7)) {
            return true;
        }
    }
    return false;
}

static bool terminal_possible(const uint16_t *board, int active, int hand,
                              int cells, int left, const int32_t *preview) {
    if (left > 3 || !hand) return true;
    const TerminalIndex *index = &terminal_layers[left];
    if (!index->count || cells + 4 * left > BOARD_COLS * index->height) return true;
    uint64_t mask = 0;
    for (int i = 0; i < index->height; ++i) {
        int row = board[BOARD_ROWS - 1 - i];
        if (row == 1023) return true;
        if (!row) {
            /* Boards with an empty internal row lie outside the compiled domain. */
            for (int j = 0; j < BOARD_ROWS - 1 - i; ++j)
                if (board[j]) return true;
            break;
        }
        mask |= (uint64_t)row << (10 * i);
    }
    size_t lo = 0, hi = index->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (index->boards[mid] < mask) lo = mid + 1;
        else hi = mid;
    }
    if (lo == index->count || index->boards[lo] != mask) return false;
    return terminal_word(index->words + lo * index->width, preview, hand, left, active, 0, 1);
}
