#include "visible_survival.c"

enum { PathCapacity = 7 };
typedef enum { PathKeepAny, PathKeepFirst, PathKeepAll } PathBankRule;
typedef struct {
    PCSearch search;
    int horizon;
    int max_final_height;
    PathBankRule bank_rule;
    uint16_t boards[PathCapacity][BOARD_ROWS];
    int32_t effects[PathCapacity][5];
    int8_t keys[PathCapacity][LOCK_MAX_KEYS];
    int8_t holds[PathCapacity];
} PathSearch;

static bool find_path(PathSearch* view, const uint16_t* board,
                            int hand, int bank, int combo, int ply, int rows_needed) {
    PCSearch* work = &view->search;
    if (pc_limit_reached(work)) return false;
    int active = work->pieces[ply];
    if (pc_cached(work, board, active, hand, ply, bank, combo,
                  view->horizon-ply, -rows_needed))
        return false;
    for (int swap = 0; swap <= 1; ++swap) {
        if (swap && hand == active) continue;
        int kind = swap ? hand : active;
        int next_hand = swap ? active : hand;
        LockPath* paths = work->locks + ply * LockCapacity;
        int count = survival_lock_paths(board, kind, swap, paths);
        if (count < 0) { work->limit = -1; return false; }
        for (int index = 0; index < count; ++index) {
            if (pc_limit_reached(work)) return false;
            ++work->nodes;
            const LockPath* path = paths + index;
            uint16_t* after = view->boards[ply];
            memcpy(after, board, BOARD_ROWS*sizeof(*board));
            int rows, next_bank, next_combo;
            float attack;
            b2b_lock_score_c(after, BOARD_ROWS, kind, path->rotation, path->norm_col,
                             path->landing_row, path->spin, bank, combo,
                             &rows, &attack, &next_bank, &next_combo);
            bool keep = view->bank_rule == PathKeepAll ||
                        (view->bank_rule == PathKeepFirst && !ply);
            if ((keep && next_bank < bank) || board_topped_out(after, BOARD_ROWS))
                continue;
            if (work->max_holes < BOARD_ROWS * BOARD_COLS &&
                count_enclosed_cells(after, max_stack_height_c(after, BOARD_ROWS)) > work->max_holes)
                continue;
            int remaining = rows_needed > rows ? rows_needed - rows : 0;
            if (ply + 1 == view->horizon) {
                if (remaining || (view->max_final_height < BOARD_ROWS &&
                                  max_stack_height_c(after, BOARD_ROWS) > view->max_final_height))
                    continue;
            } else {
                if (remaining > 4 * (view->horizon-ply-1)) continue;
                if (!find_path(view, after, next_hand, next_bank, next_combo,
                                     ply+1, remaining)) {
                    if (work->limit) return false;
                    continue;
                }
            }
            if (pc_limit_reached(work)) return false;
            view->holds[ply] = next_hand;
            int32_t effects[5] = {next_bank, next_combo, rows, (int32_t)attack, 0};
            memcpy(view->effects[ply], effects, sizeof(effects));
            memcpy(view->keys[ply], path->keys, path->length);
            memset(view->keys[ply] + path->length, KEY_PAD, LOCK_MAX_KEYS - path->length);
            return true;
        }
    }
    return false;
}

/* Return 0 for a witness, 1 for exhaustive failure, 3 for a node or time
   limit, and -1 for invalid input or incomplete move enumeration. For a
   suffix impossibility proof, allowing B2B breaks expands the search. */
int visible_survival_path_c(const uint16_t* board, const int32_t* pieces,
                            int horizon, int hold, int bank, int combo, int max_holes,
                            int preserve, int min_rows, int max_final_height,
                            double seconds, int64_t max_nodes,
                            int64_t* nodes, uint16_t* boards, int32_t* effects,
                            int8_t* keys, int8_t* holds) {
    *nodes = 0;
    if (horizon < 1 || horizon > PathCapacity || hold < 1 || hold > 7 ||
        preserve < 0 || preserve > 2 || min_rows < 0 || min_rows > 4*horizon ||
        max_final_height < 0 || max_final_height > BOARD_ROWS ||
        bank < -1 || bank > INT32_MAX-PathCapacity || combo < -1 || combo > 100 ||
        max_holes < 0 || !isfinite(seconds) || seconds <= 0 || max_nodes < 1)
        return -1;
    for (int i = 0; i < horizon; ++i)
        if (pieces[i] < 1 || pieces[i] > 7) return -1;
    for (int i = 0; i < BOARD_ROWS; ++i)
        if (board[i] >= 1023) return -1;
    if (board_topped_out(board, BOARD_ROWS) ||
        (max_holes < BOARD_ROWS * BOARD_COLS &&
         count_enclosed_cells(board, max_stack_height_c(board, BOARD_ROWS)) > max_holes))
        return -1;
    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    PathSearch view = {.search = {.pieces=pieces, .max_holes=max_holes,
        .stop=omp_get_wtime()+seconds, .max_nodes=max_nodes}, .horizon=horizon,
        .max_final_height=max_final_height,
         .bank_rule=(PathBankRule)preserve};
    PCSearch* work = &view.search;
    work->locks = malloc(horizon * LockCapacity * sizeof(*work->locks));
    work->cache = calloc(PC_CACHE_SIZE, sizeof(*work->cache));
    int status = -1;
    if (work->locks && work->cache) {
        status = find_path(&view, board, hold, bank, combo, 0, min_rows) ? 0 : 1;
        if (!status && !work->limit && omp_get_wtime() < work->stop) {
            memcpy(boards, view.boards, horizon * sizeof(view.boards[0]));
            memcpy(effects, view.effects, horizon * sizeof(view.effects[0]));
            memcpy(keys, view.keys, horizon * sizeof(view.keys[0]));
            memcpy(holds, view.holds, horizon * sizeof(view.holds[0]));
        }
    }
    *nodes = work->nodes;
    free(work->locks);
    free(work->cache);
    if (work->limit < 0) return -1;
    return work->limit > 0 || omp_get_wtime() >= work->stop ? 3 : status;
}
