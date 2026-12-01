#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

/* Search six already visible locks from an occupied hold. A completed first-move
   search must prove that every surviving route spends the bank now. */
enum { Horizon = 6, LockCapacity = SURVIVAL_LOCK_CAPACITY + BOARD_COLS };
typedef struct {
    PCSearch search;
    bool keep_first;
    uint16_t boards[Horizon][BOARD_ROWS];
    int32_t effects[Horizon][5];
    int8_t keys[Horizon][LOCK_MAX_KEYS];
    int8_t holds[Horizon];
} VisibleSearch;

static bool surviving_route(VisibleSearch* view, const uint16_t* board,
                            int hand, int bank, int combo, int ply) {
    PCSearch* work = &view->search;
    if (pc_limit_reached(work)) return false;
    int active = work->pieces[ply];
    if (pc_cached(work, board, active, hand, ply, bank, combo, Horizon-ply, 0))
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
            if ((((view->keep_first && !ply) || (!view->keep_first && ply)) && next_bank < bank) || board_topped_out(after, BOARD_ROWS))
                continue;
            int height = max_stack_height_c(after, BOARD_ROWS);
            if (count_enclosed_cells(after, height) > work->max_holes) continue;
            if (ply + 1 < Horizon && !surviving_route(view, after, next_hand, next_bank,
                                                       next_combo, ply+1)) {
                if (work->limit) return false;
                continue;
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

/* 0 live route with a preserving first move, 1 no eligible rescue, 2 proved necessary break and
   witness, 3 deadline/node abstention, -1 invalid input or incomplete enumeration. */
int visible_survival_c(const uint16_t* board, const int32_t* pieces, int hold,
                       int bank, int combo, int max_holes, double seconds,
                       int64_t max_nodes, int64_t* nodes, uint16_t* boards,
                       int32_t* effects, int8_t* keys, int8_t* holds) {
    if (hold < 1 || hold > 7 || bank < 0 || bank > INT32_MAX-Horizon ||
        combo < -1 || combo > 100 || max_holes < 0 || !isfinite(seconds) || seconds <= 0 || max_nodes < 1)
        return -1;
    for (int i = 0; i < Horizon; ++i)
        if (pieces[i]<1 || pieces[i]>7) return -1;
    for (int i = 0; i < BOARD_ROWS; ++i)
        if (board[i]>=1023) return -1;
    int height = max_stack_height_c(board, BOARD_ROWS);
    if (board_topped_out(board, BOARD_ROWS) || count_enclosed_cells(board, height) > max_holes)
        return -1;
    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    VisibleSearch view = {.search = {.pieces=pieces,.max_holes=max_holes,
        .stop=omp_get_wtime()+seconds,.max_nodes=max_nodes}, .keep_first=true};
    PCSearch* work=&view.search;
    work->locks=malloc(Horizon*LockCapacity*sizeof(*work->locks));
    work->cache=calloc(PC_CACHE_SIZE,sizeof(*work->cache));
    int status=-1;
    if (work->locks && work->cache) {
        if (surviving_route(&view,board,hold,bank,combo,0)) status=0;
        else if (!work->limit) {
            view.keep_first=false;
            memset(work->cache,0,PC_CACHE_SIZE*sizeof(*work->cache));
            if (surviving_route(&view,board,hold,bank,combo,0)) {
                memcpy(boards,view.boards,sizeof(view.boards));
                memcpy(effects,view.effects,sizeof(view.effects));
                memcpy(keys,view.keys,sizeof(view.keys));
                memcpy(holds,view.holds,sizeof(view.holds));
                status=2;
            } else if (!work->limit) status=1;
        }
    }
    *nodes=work->nodes;
    free(work->locks);
    free(work->cache);
    if (work->limit < 0) return -1;
    return work->limit > 0 || omp_get_wtime() >= work->stop ? 3 : status;
}
