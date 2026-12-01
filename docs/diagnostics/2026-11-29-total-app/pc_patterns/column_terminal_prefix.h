/* Optimistically place the fourth-last piece in the remaining indexed rectangle. */
typedef struct {
    uint64_t tile;
    bool floor;
} TerminalFootprint;

static TerminalFootprint terminal_tiles[8][600];
static int terminal_counts[8];
static bool terminal_prefix_ready;

void terminal_prefix_init(void) {
    if (terminal_prefix_ready) return;
    int limit = terminal_filters[3].height;
    if (!b2b_initialized) b2b_init_pieces();
    for (int kind = 1; kind <= 7; ++kind) {
        for (int rot = 0; rot < ROTATIONS; ++rot) {
            const PieceOrientation *shape = &B2B_PIECES[kind].orientations[rot];
            int height = shape->max_row - shape->min_row + 1;
            int width = shape->max_col - shape->min_col + 1;
            for (int y = 0; y + height <= limit; ++y) {
                for (int x = 0; x + width <= 10; ++x) {
                    uint64_t tile = 0;
                    for (int row = 0; row < height; ++row) {
                        unsigned mask = shape->row_masks[shape->max_row - row] >> shape->min_col;
                        tile |= (uint64_t)mask << (10 * (y + row) + x);
                    }
                    bool seen = false;
                    for (int j = 0; j < terminal_counts[kind]; ++j)
                        seen |= terminal_tiles[kind][j].tile == tile;
                    if (!seen)
                        terminal_tiles[kind][terminal_counts[kind]++] =
                            (TerminalFootprint){tile, y == 0};
                }
            }
        }
    }
    terminal_prefix_ready = true;
}

static bool terminal_prefix_possible(const uint16_t *board, int kind, int hand,
                                     const int32_t *next, int cells) {
    const FoldedTerminal *index = &terminal_filters[3];
    if (!terminal_prefix_ready || !index->first || cells + 16 > 10 * index->height) return true;
    uint64_t before = 0;
    bool gap = false;
    for (int i = 0; i < index->height; ++i) {
        unsigned row = board[BOARD_ROWS - 1 - i];
        if (row == 1023 || (row && gap)) return true;
        if (!row) gap = true;
        before |= (uint64_t)row << (10 * i);
    }
    for (int i = 0; i < BOARD_ROWS - index->height; ++i)
        if (board[i]) return true;
    int rows = (cells + 16) / 10;
    uint64_t word = public_words[3][next[0]][hand][next[1]][next[2]];
    for (int j = 0; j < terminal_counts[kind]; ++j) {
        TerminalFootprint fp = terminal_tiles[kind][j];
        if ((before & fp.tile) || (fp.tile >> (10 * rows)) ||
            (!fp.floor && !(before & (fp.tile >> 10)))) continue;
        uint64_t filled = before | fp.tile, after = 0;
        int pos = 0;
        for (int i = 0; i < rows; ++i) {
            unsigned row = (filled >> (10 * i)) & 1023;
            if (row == 1023) continue;
            after |= (uint64_t)row << pos;
            pos += 10;
        }
        uint64_t hash = terminal_hash(after);
        uint64_t a = rotate_word(index->first[hash & index->mask], (-(hash >> 24)) & 63);
        uint64_t b = rotate_word(index->second[(hash >> 32) & index->mask], (-(hash >> 56)) & 63);
        if (a & b & word) return true;
    }
    return false;
}
