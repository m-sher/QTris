#include "column_pc_repair.c"

#define RETURN_LOCKS 5

typedef struct {
    ColumnSearch columns;
    const uint16_t* target;
    int start_bank, start_hold, end_hold, end_bank, end_combo, cut;
    int64_t best_credit[2], best_attack[2], vertical_rejects;
    ColumnLock witness[2][COLUMN_REPAIR_LOCKS];
} SurfaceReturn;

static int volume(const uint16_t* board) {
    int total = 0;
    for (int row = 0; row < BOARD_ROWS; ++row)
        total += __builtin_popcount(board[row]);
    return total;
}

static bool target_columns(const uint16_t* board, const uint16_t* target,
                           int rows, uint64_t* deficit) {
    int counts[BOARD_COLS];
    for (int col = 0; col < BOARD_COLS; ++col) counts[col] = rows;
    for (int row = 0; row < BOARD_ROWS; ++row) {
        unsigned added = target[row] & ~board[row], removed = board[row] & ~target[row];
        for (; added; added &= added - 1) ++counts[__builtin_ctz(added)];
        for (; removed; removed &= removed - 1) --counts[__builtin_ctz(removed)];
    }
    *deficit = 0;
    for (int col = 0; col < BOARD_COLS; ++col) {
        if (counts[col] < 0 || counts[col] >= 32) return false;
        *deficit |= (uint64_t)counts[col] << (COLUMN_WORD_BITS * col);
    }
    return true;
}

static bool target_rows(const uint16_t* board, const uint16_t* target, int left) {
    for (int row = 0; row < left; ++row)
        if (target[row]) return false;
    unsigned options = 1, limit = (1u << (left + 1)) - 1;
    for (int row = BOARD_ROWS - 1; row >= 0; --row) {
        unsigned following = (options << 1) & limit;
        for (unsigned keep = options; keep; keep &= keep - 1) {
            int shift = __builtin_ctz(keep);
            if (row + shift < BOARD_ROWS && !(board[row] & ~target[row + shift]))
                following |= 1u << shift;
        }
        options = following;
        if (!options) return false;
    }
    return options & (1u << left);
}

static void surface_search(SurfaceReturn* ctx, const uint16_t* board, int hold,
                           int bank, int combo, int cells, int left_rows, int ply,
                           int64_t gross, uint64_t deficit, uint32_t pool) {
    ColumnSearch* columns = &ctx->columns;
    PCSearch* walk = &columns->walk;
    int active = walk->pieces[ply];
    if (pc_limit_reached(walk) ||
        pc_cached(walk, board, active, hold, ply, bank, combo, walk->depth - ply, gross)) return;
    for (int swap = 0; swap < 2; ++swap) {
        if (swap && active == hold) continue;
        int kind = swap ? hold : active;
        LockPath* paths = walk->locks + (2 * ply + swap) * COLUMN_LOCK_CAPACITY;
        int count = survival_lock_paths(board, kind, swap, paths);
        if (count < 0) { walk->limit = -1; return; }
        for (int i = 0; i < count; ++i) {
            if (pc_limit_reached(walk)) return;
            ++walk->nodes;
            const LockPath* lock = &paths[i];
            // Prevent a placement from adding cells to any buried row.
            if (lock->landing_row + B2B_PIECES[kind].orientations[lock->rotation].max_row >= ctx->cut)
                continue;
            uint64_t footprint = columns->vector[kind][lock->rotation] <<
                                 (COLUMN_WORD_BITS * lock->norm_col);
            if (!columns_fit(deficit, footprint)) { ++columns->rejected; continue; }
            uint64_t next_deficit = deficit - footprint;
            uint32_t next_pool = pool - column_piece(kind);
            if (!column_possible(columns, next_deficit, next_pool)) {
                if (walk->limit) return;
                ++columns->rejected;
                continue;
            }
            ColumnLock* step = &columns->route[ply];
            memcpy(step->board, board, sizeof(step->board));
            int rows, next_bank, next_combo;
            float attack;
            b2b_lock_score_c(step->board, BOARD_ROWS, kind, lock->rotation, lock->norm_col,
                             lock->landing_row, lock->spin, bank, combo, &rows, &attack,
                             &next_bank, &next_combo);
            int after_cells = cells + 4 - BOARD_COLS * rows;
            if (rows > left_rows || next_bank < bank || (!after_cells && !ctx->end_hold) ||
                board_topped_out(step->board, BOARD_ROWS)) continue;
            int height = max_stack_height_c(step->board, BOARD_ROWS);
            if (height * BOARD_COLS - after_cells > walk->max_holes &&
                count_enclosed_cells(step->board, height) > walk->max_holes) continue;
            if (!target_rows(step->board, ctx->target, left_rows - rows)) {
                ++ctx->vertical_rejects;
                continue;
            }
            step->hold = swap ? active : hold;
            step->step = (PCStep){
                .move = {swap, lock->rotation, lock->norm_col, lock->landing_row, lock->spin},
                .effects = {next_bank, next_combo, rows, (int32_t)attack, 0},
            };
            memcpy(step->step.keys, lock->keys, (size_t)lock->length);
            memset(step->step.keys + lock->length, KEY_PAD, LOCK_MAX_KEYS - lock->length);
            int64_t total = gross + (int32_t)attack;
            if (ply + 1 < walk->depth) {
                surface_search(ctx, step->board, step->hold, next_bank, next_combo,
                               after_cells, left_rows - rows, ply + 1, total,
                               next_deficit, next_pool);
                if (walk->limit) return;
                continue;
            }
            if (left_rows != rows || memcmp(step->board, ctx->target, sizeof(step->board))) continue;
            if (ctx->end_hold && (step->hold != ctx->end_hold || next_bank != ctx->end_bank ||
                                  next_combo != ctx->end_combo)) continue;
            int64_t credit = total + next_bank - ctx->start_bank;
            for (int type = 0; type <= (step->hold == ctx->start_hold); ++type) {
                if (credit < ctx->best_credit[type] ||
                    (credit == ctx->best_credit[type] && total <= ctx->best_attack[type])) continue;
                ctx->best_credit[type] = credit;
                ctx->best_attack[type] = total;
                memcpy(ctx->witness[type], columns->route, sizeof(ctx->witness[type]));
            }
        }
    }
}

static int surface_solve(const uint16_t* board, const uint16_t* target, const int32_t* raw,
                          int hold, int bank, int combo, double seconds, int64_t max_nodes,
                          int64_t* stats, int8_t* keys, int32_t* effects, uint16_t* boards,
                          int8_t* holds, int depth, int end_hold, int end_bank, int end_combo,
                          int cut) {
    int cells = volume(board);
    int removed = cells + 4 * depth - volume(target);
    if (depth < 1 || depth > COLUMN_REPAIR_LOCKS || removed < 0 || removed % BOARD_COLS ||
        removed / BOARD_COLS > 4 * depth || (!end_hold && (!cells || cells != volume(target))) || hold < 1 || hold > 7 || bank < 4 ||
        bank > INT32_MAX - depth || combo < -1 || combo > 100 ||
        seconds <= 0 || max_nodes < 1 || cut < 1 || cut > BOARD_ROWS ||
        memcmp(board + cut, target + cut, (BOARD_ROWS - cut) * sizeof(*board))) return -1;
    for (int i = 0; i < depth; ++i) if (raw[i] < 1 || raw[i] > 7) return -1;
    for (int i = 0; i < BOARD_ROWS; ++i)
        if ((board[i] | target[i]) & ~1023 || board[i] == 1023 || target[i] == 1023) return -1;
    double stop = omp_get_wtime() + seconds;
    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    SurfaceReturn ctx = {
        .columns.walk = {.pieces = raw, .depth = depth, .max_holes = end_hold ? BOARD_ROWS * BOARD_COLS : 50,
                         .max_nodes = max_nodes, .stop = stop},
        .target = target, .start_bank = bank, .start_hold = hold,
        .end_hold = end_hold, .end_bank = end_bank, .end_combo = end_combo, .cut = cut,
        .best_credit = {-1, -1},
    };
    ColumnSearch* columns = &ctx.columns;
    PCSearch* walk = &columns->walk;
    uint64_t deficit;
    int rows = removed / BOARD_COLS;
    if (target_columns(board, target, rows, &deficit) && target_rows(board, target, rows)) {
        uint32_t pool = column_piece(hold);
        for (int i = 0; i < depth; ++i) pool += column_piece(raw[i]);
        columns->memo = calloc(COLUMN_CACHE_SIZE, sizeof(ColumnMemo));
        walk->locks = malloc(depth * 2 * COLUMN_LOCK_CAPACITY * sizeof(LockPath));
        walk->cache = calloc(PC_CACHE_SIZE, sizeof(PCCacheEntry));
        if (columns->memo && walk->locks && walk->cache) {
            column_patterns(columns);
            if (column_possible(columns, deficit, pool))
                surface_search(&ctx, board, hold, bank, combo, cells, rows,
                               0, 0, deficit, pool);
        } else walk->limit = -1;
        free(walk->cache);
        free(walk->locks);
        free(columns->memo);
    }
    if (walk->limit < 0) return -1;
    stats[0] = walk->nodes;
    stats[1] = columns->rejected;
    stats[2] = ctx.vertical_rejects;
    for (int type = 0; type < 2; ++type) {
        stats[3 + type] = ctx.best_credit[type];
        if (ctx.best_credit[type] < 0) continue;
        for (int i = 0; i < depth; ++i) {
            int row = type * depth + i;
            const ColumnLock* step = &ctx.witness[type][i];
            memcpy(keys + row * LOCK_MAX_KEYS, step->step.keys, sizeof(step->step.keys));
            memcpy(effects + row * 5, step->step.effects, sizeof(step->step.effects));
            memcpy(boards + row * BOARD_ROWS, step->board, sizeof(step->board));
            holds[row] = step->hold;
        }
    }
    return walk->limit;
}

int surface_return_five_c(const uint16_t* board, const uint16_t* target, const int32_t* raw,
                          int hold, int bank, int combo, double seconds, int64_t max_nodes,
                          int64_t* stats, int8_t* keys, int32_t* effects, uint16_t* boards,
                          int8_t* holds) {
    return surface_solve(board, target, raw, hold, bank, combo, seconds, max_nodes,
                         stats, keys, effects, boards, holds, RETURN_LOCKS, 0, 0, 0, BOARD_ROWS);
}

int surface_return_above_cut_c(const uint16_t* board, const uint16_t* target, const int32_t* raw,
                              int hold, int bank, int combo, double seconds, int64_t max_nodes,
                              int64_t* stats, int8_t* keys, int32_t* effects, uint16_t* boards,
                              int8_t* holds, int cut) {
    return surface_solve(board, target, raw, hold, bank, combo, seconds, max_nodes,
                         stats, keys, effects, boards, holds, RETURN_LOCKS, 0, 0, 0, cut);
}

int surface_endpoint_c(const uint16_t* board, const uint16_t* target, const int32_t* raw,
                       int hold, int bank, int combo, double seconds, int64_t max_nodes,
                       int64_t* stats, int8_t* keys, int32_t* effects, uint16_t* boards,
                       int8_t* holds, int depth, int end_hold, int end_bank, int end_combo) {
    if (end_hold < 1 || end_hold > 7) return -1;
    return surface_solve(board, target, raw, hold, bank, combo, seconds, max_nodes,
                         stats, keys, effects, boards, holds, depth, end_hold, end_bank, end_combo,
                         BOARD_ROWS);
}
