#include "column_pc_repair_strict.c"

int departure_columns(const uint16_t* boards, const uint8_t* holds, int count,
                      const uint8_t* preview, const uint8_t* draws, int worlds,
                      double seconds, int8_t* status) {
    if (count < 0 || worlds < 1 || worlds > 7) return -1;
    memset(status, -1, (size_t)count * worlds);
    ColumnSearch search = {
        .walk = {.stop = omp_get_wtime() + seconds, .max_nodes = INT64_MAX},
        .memo = calloc(COLUMN_CACHE_SIZE, sizeof(ColumnMemo)),
    };
    if (!search.memo) return -1;
    if (!b2b_initialized) b2b_init_pieces();
    column_patterns(&search);
    uint32_t shared = 0;
    for (int i = 0; i < 5; ++i) shared += column_piece(preview[i]);
    for (int i = 0; i < count && !pc_limit_reached(&search.walk); ++i) {
        const uint16_t* board = boards + (size_t)i * BOARD_ROWS;
        int cells = 0;
        for (int r = 0; r < BOARD_ROWS; ++r) cells += __builtin_popcount(board[r]);
        uint64_t deficit;
        int8_t* row = status + (size_t)i * worlds;
        if (!pc_board_bound(board, cells, 6) ||
            !column_deficit(board, (cells + 24) / BOARD_COLS, &deficit)) {
            memset(row, 0, (size_t)worlds);
            continue;
        }
        uint32_t stock = shared + column_piece(holds[i]);
        for (int w = 0; w < worlds; ++w) {
            bool possible = column_possible(&search, deficit, stock + column_piece(draws[w]));
            if (search.walk.limit) break;
            row[w] = possible;
        }
    }
    free(search.memo);
    return 0;
}
