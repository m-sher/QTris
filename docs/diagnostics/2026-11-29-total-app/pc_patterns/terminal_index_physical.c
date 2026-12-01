/* Retain terminal words admitted by the strict solver's physical placement enumerator. */
#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

typedef struct {
    uint64_t board, words;
} PhysicalEnding;

static uint64_t final_words(const PhysicalEnding *ends, size_t size, uint64_t board) {
    size_t lo = 0, hi = size;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (ends[mid].board < board) lo = mid + 1;
        else hi = mid;
    }
    return lo < size && ends[lo].board == board ? ends[lo].words : 0;
}

static uint64_t playable(uint64_t word, int depth, uint64_t available,
                         const PhysicalEnding *ends, size_t end_count, LockPath *paths) {
    uint16_t board[BOARD_ROWS] = {0};
    for (int i = 0; i < 6; ++i) board[BOARD_ROWS - 1 - i] = (word >> (10 * i)) & 1023;
    uint64_t result = 0;
    for (int kind = 1; kind <= 7; ++kind) {
        uint64_t prefix = UINT64_C(1) << (kind - 1);
        uint64_t wanted = 0;
        for (int j = 0; j < (depth == 1 ? 1 : 7); ++j)
            wanted |= available & (prefix << (7 * j));
        if (!wanted) continue;
        for (int swap = 0; swap <= 1 && (wanted & ~result); ++swap) {
            int count = survival_lock_paths(board, kind, swap, paths);
            if (count < 0) { fprintf(stderr, "Movement overflow\n"); exit(1); }
            for (int i = 0; i < count; ++i) {
                const LockPath *p = &paths[i];
                uint16_t after[BOARD_ROWS];
                memcpy(after, board, sizeof(after));
                int lines, bank, combo;
                float attack;
                b2b_lock_score_c(after, BOARD_ROWS, kind, p->rotation, p->norm_col,
                                 p->landing_row, p->spin, 4, -1,
                                 &lines, &attack, &bank, &combo);
                if (bank < 4) continue;
                uint64_t mask = 0;
                bool tall = false;
                for (int j = 0; j < BOARD_ROWS - 4; ++j) tall |= after[j] != 0;
                if (tall) continue;
                for (int j = 0; j < 4; ++j)
                    mask |= (uint64_t)after[BOARD_ROWS - 1 - j] << (10 * j);
                if (depth == 1) {
                    if (!mask) result |= prefix;
                } else {
                    uint64_t last = final_words(ends, end_count, mask);
                    while (last) {
                        int second = __builtin_ctzll(last);
                        result |= prefix << (7 * second);
                        last &= last - 1;
                    }
                }
            }
        }
    }
    if (result & ~available) { fprintf(stderr, "Uncatalogued physical word\n"); exit(1); }
    return result;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: terminal_index_physical BOARDS WORDS OUT_BOARDS OUT_WORDS\n");
        return 1;
    }
    FILE *data = fopen(argv[1], "rb"), *words = fopen(argv[2], "rb");
    if (!data || !words) return 1;
    FILE *out = fopen(argv[3], "wbx"), *recipes = fopen(argv[4], "wbx");
    if (!out || !recipes) return 1;
    b2b_init_pieces();
    PhysicalEnding ends[1024];
    size_t count = 0;
    LockPath *paths = malloc((SURVIVAL_LOCK_CAPACITY + BOARD_COLS) * sizeof(*paths));
    if (!paths) return 1;
    for (int layer = 0; layer <= 1; ++layer) {
        rewind(data);
        rewind(words);
        size_t saved[3] = {0}, coverage[3] = {0};
        uint8_t record[12];
        while (fread(record, 1, sizeof(record), data) == sizeof(record)) {
            int depth = record[8];
            if (depth != 1 && depth != 2) return 1;
            int width = depth == 1 ? 1 : 7;
            uint64_t board = 0, available = 0;
            memcpy(&board, record, 8);
            if (fread(&available, 1, width, words) != (size_t)width) return 1;
            if (!layer && depth != 1) continue;
            uint64_t ok = (layer && depth == 1) ? final_words(ends, count, board)
                : playable(board, depth, available, ends, count, paths);
            if (!ok) continue;
            ++saved[depth];
            coverage[depth] += __builtin_popcountll(ok);
            if (!layer) {
                if (count == sizeof(ends)/sizeof(*ends)) return 1;
                ends[count++] = (PhysicalEnding){board, ok};
            } else {
                record[11] = (uint8_t)__builtin_popcountll(ok);
                record[10] = 0;
                for (int j = 0; j < 49; ++j)
                    if (ok & (UINT64_C(1) << j)) record[10] |= 1u << (j % 7);
                if (fwrite(record, 1, sizeof(record), out) != sizeof(record) ||
                    fwrite(&ok, 1, width, recipes) != (size_t)width) return 1;
            }
        }
        if (!feof(data) || fgetc(words) != EOF) return 1;
        printf("pass %d: boards %zu/%zu words %zu/%zu\n", layer, saved[1], saved[2],
               coverage[1], coverage[2]);
        fflush(stdout);
    }
    free(paths);
    fclose(data);
    fclose(words);
    if (fclose(out) || fclose(recipes)) return 1;
    return 0;
}
