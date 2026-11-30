#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

#define COLUMN_REPAIR_LOCKS 7
#define COLUMN_PROFILE_GROUPS 5
#define COLUMN_WORD_BITS 6
#define COLUMN_POOL_BITS 4
#define COLUMN_CACHE_SIZE (1u << 13)
#define COLUMN_LOCK_CAPACITY (SURVIVAL_LOCK_CAPACITY + BOARD_COLS)
#define COLUMN_GUARD UINT64_C(0x820820820820820)

typedef struct {
    uint64_t deficit;
    uint32_t pool;
    bool possible;
} ColumnMemo;

typedef struct {
    PCStep step;
    uint16_t board[BOARD_ROWS];
    int8_t hold;
} ColumnLock;

typedef struct {
    PCSearch walk;
    uint64_t vector[8][ROTATIONS];
    uint64_t patterns[COLUMN_PROFILE_GROUPS][8];
    int pattern_count[COLUMN_PROFILE_GROUPS];
    ColumnMemo* memo;
    ColumnLock route[COLUMN_REPAIR_LOCKS], best[COLUMN_REPAIR_LOCKS];
    int supply;
    int64_t threshold;
    int64_t trials, rejected, memo_hits;
    bool accepted, wildcard_final;
} ColumnSearch;

static const int column_group[8] = {-1, 0, 1, 1, 2, 3, 4, 3};

static uint32_t column_piece(int kind) {
    return UINT32_C(1) << (COLUMN_POOL_BITS * column_group[kind]);
}

static uint64_t column_hash(uint64_t deficit, uint32_t pool) {
    uint64_t h = deficit ^ (pool * UINT64_C(0x9e3779b97f4a7c15));
    h ^= h >> 32;
    h *= UINT64_C(0xd6e8feb86659fd93);
    return h ^ (h >> 32);
}

static bool columns_fit(uint64_t deficit, uint64_t piece) {
    return (((deficit | COLUMN_GUARD) - piece) & COLUMN_GUARD) == COLUMN_GUARD;
}

static void column_patterns(ColumnSearch* search) {
    for (int kind = 1; kind <= 7; ++kind) {
        int group = column_group[kind];
        for (int rot = 0; rot < ROTATIONS; ++rot) {
            const PieceOrientation* shape = &B2B_PIECES[kind].orientations[rot];
            uint64_t pattern = 0;
            for (int col = shape->min_col; col <= shape->max_col; ++col) {
                int cells = 0;
                for (int row = 0; row < 4; ++row)
                    cells += (shape->row_masks[row] >> col) & 1;
                pattern |= (uint64_t)cells << (COLUMN_WORD_BITS * (col - shape->min_col));
            }
            search->vector[kind][rot] = pattern;
            int used = search->pattern_count[group], found = 0;
            for (int i = 0; i < used; ++i) found |= search->patterns[group][i] == pattern;
            if (!found) search->patterns[group][search->pattern_count[group]++] = pattern;
        }
    }
}

static bool column_possible(ColumnSearch* search, uint64_t deficit, uint32_t pool) {
    if (!deficit) return !search->wildcard_final || !pool;
    if ((++search->trials & 127) == 0 && pc_limit_reached(&search->walk)) return false;
    ColumnMemo* item = &search->memo[column_hash(deficit, pool) & (COLUMN_CACHE_SIZE - 1)];
    if (item->deficit == deficit && item->pool == pool) {
        ++search->memo_hits;
        return item->possible;
    }
    int shift = COLUMN_WORD_BITS * (__builtin_ctzll(deficit) / COLUMN_WORD_BITS);
    uint64_t left = deficit >> shift;
    bool possible = false;
    for (int group = 0; group < COLUMN_PROFILE_GROUPS && !possible; ++group) {
        uint32_t decrement = UINT32_C(1) << (COLUMN_POOL_BITS * group);
        if (!(pool & (15 * decrement))) continue;
        for (int i = 0; i < search->pattern_count[group]; ++i) {
            uint64_t candidate = search->patterns[group][i];
            if (columns_fit(left, candidate) &&
                column_possible(search, deficit - (candidate << shift), pool - decrement)) {
                possible = true;
                break;
            }
            if (search->walk.limit) return false;
        }
    }
    *item = (ColumnMemo){deficit, pool, possible};
    return possible;
}

static bool column_deficit(const uint16_t* board, int rows, uint64_t* deficit) {
    int counts[BOARD_COLS] = {0};
    for (int r = 0; r < BOARD_ROWS; ++r) {
        unsigned mask = board[r];
        while (mask) {
            ++counts[__builtin_ctz(mask)];
            mask &= mask - 1;
        }
    }
    *deficit = 0;
    for (int col = 0; col < BOARD_COLS; ++col) {
        if (counts[col] > rows) return false;
        *deficit |= (uint64_t)(rows - counts[col]) << (COLUMN_WORD_BITS * col);
    }
    return true;
}

static void column_search(ColumnSearch* search, const uint16_t* board, int active, int hold,
                          int draw, int bank, int combo, int cells, int64_t earned,
                          int ply, uint64_t deficit, uint32_t pool) {
    PCSearch* walk = &search->walk;
    int remaining = walk->depth - ply;
    if (pc_limit_reached(walk) ||
        pc_cached(walk, board, active, hold, draw, bank, combo, remaining, earned)) return;
    LockPath* locks[2] = {
        walk->locks + 2 * ply * COLUMN_LOCK_CAPACITY,
        walk->locks + (2 * ply + 1) * COLUMN_LOCK_CAPACITY,
    };
    int kinds[2] = {active, hold ? hold : (draw < search->supply ? walk->pieces[draw] : 0)};
    int count[2] = {0, 0}, index[2] = {0, 0};
    for (int swap = 0; swap < 2; ++swap) {
        if (!kinds[swap] ||
            (swap && (active == hold || (!hold && search->supply == walk->depth)))) continue;
        count[swap] = survival_lock_paths(board, kinds[swap], swap, locks[swap]);
        if (count[swap] < 0) {
            walk->limit = -1;
            return;
        }
    }

    while (index[0] < count[0] || index[1] < count[1]) {
        if (pc_limit_reached(walk)) return;
        ++walk->nodes;
        bool swap = index[0] == count[0] ||
            (index[1] < count[1] &&
             locks[1][index[1]].length <= locks[0][index[0]].length);
        const LockPath* lock = &locks[swap][index[swap]++];
        int kind = kinds[swap];
        uint64_t next_deficit = 0;
        uint32_t next_pool = 0;
        if (search->memo) {
            uint64_t columns = search->vector[kind][lock->rotation] <<
                (COLUMN_WORD_BITS * lock->norm_col);
            if (!columns_fit(deficit, columns)) {
                ++search->rejected;
                continue;
            }
            next_deficit = deficit - columns;
            next_pool = pool - column_piece(kind);
            if (!column_possible(search, next_deficit, next_pool)) {
                if (walk->limit) return;
                ++search->rejected;
                continue;
            }
        }

        ColumnLock* item = &search->route[ply];
        memcpy(item->board, board, sizeof(item->board));
        int lines, next_bank, next_combo;
        float attack;
        b2b_lock_score_c(item->board, BOARD_ROWS, kind, lock->rotation, lock->norm_col,
                         lock->landing_row, lock->spin, bank, combo, &lines, &attack,
                         &next_bank, &next_combo);
        if (!(attack < (float)INT32_MAX)) {
            walk->limit = -1;
            return;
        }
        int after_cells = cells + 4 - BOARD_COLS * lines;
        if (next_bank < bank || !pc_board_bound(item->board, after_cells, remaining - 1) ||
            board_topped_out(item->board, BOARD_ROWS)) continue;
        int height = max_stack_height_c(item->board, BOARD_ROWS);
        if (walk->max_holes >= 0 && height * BOARD_COLS - after_cells > walk->max_holes &&
            count_enclosed_cells(item->board, height) > walk->max_holes) continue;

        int64_t gross = earned + (int32_t)attack;
        item->hold = swap ? active : hold;
        item->step = (PCStep){
            .move = {swap, lock->rotation, lock->norm_col, lock->landing_row, lock->spin},
            .effects = {next_bank, next_combo, lines, (int32_t)attack, 0},
        };
        memcpy(item->step.keys, lock->keys, (size_t)lock->length);
        memset(item->step.keys + lock->length, KEY_PAD, LOCK_MAX_KEYS - lock->length);
        if (remaining == 1) {
            int64_t credit = gross + (next_bank >= 4 ? next_bank : 0);
            if (height == 0 && credit > walk->best_value) {
                walk->best_value = credit;
                memcpy(search->best, search->route, (size_t)walk->depth * sizeof(ColumnLock));
                if (search->threshold >= 0 && credit >= search->threshold) {
                    search->accepted = true;
                    return;
                }
            }
        } else {
            int next_active = draw + (swap && !hold);
            bool wildcard = search->wildcard_final && remaining == 2 &&
                next_active == search->supply;
            if (!wildcard && next_active >= search->supply) continue;
            int next_kind = wildcard ? PIECE_N : walk->pieces[next_active];
            column_search(search, item->board, next_kind, item->hold,
                          next_active + 1, next_bank, next_combo, after_cells, gross, ply + 1,
                          next_deficit, next_pool);
            if (walk->limit || search->accepted) return;
        }
    }
}

static int column_pc_solve_impl(const uint16_t* board, const int32_t* raw, int supply, int hold,
                               int bank, int combo, int depth, int max_holes, int64_t max_nodes,
                               double seconds, int64_t threshold, bool use_columns,
                               bool wildcard_final, int64_t* stats, int8_t* moves,
                               int8_t* keys, int32_t* effects, uint16_t* boards, int8_t* holds) {
    memset(stats, 0, 7 * sizeof(*stats));
    if (depth < 1 || depth > COLUMN_REPAIR_LOCKS || supply > 7 || hold < 0 || hold > 7)
        return -1;
    if (wildcard_final ? (depth != 7 || supply != 6 || !hold)
                       : (supply < depth || supply > depth + !hold)) return -1;
    double stop = omp_get_wtime() + seconds;
    int cells = 0;
    for (int r = 0; r < BOARD_ROWS; ++r) cells += __builtin_popcount(board[r]);
    if (!pc_board_bound(board, cells, depth) || board_topped_out(board, BOARD_ROWS)) return 0;
    int height = max_stack_height_c(board, BOARD_ROWS);
    if (max_holes >= 0 && height * BOARD_COLS - cells > max_holes &&
        count_enclosed_cells(board, height) > max_holes) return 0;

    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    ColumnSearch search = {
        .walk = {.pieces = raw, .depth = depth, .max_holes = max_holes, .max_nodes = max_nodes,
                 .best_value = -1, .stop = stop},
        .supply = supply,
        .threshold = threshold,
        .wildcard_final = wildcard_final,
    };
    uint64_t deficit = 0;
    uint32_t pool = 0;
    if (use_columns) {
        if (!column_deficit(board, (cells + 4 * depth) / BOARD_COLS, &deficit)) {
            stats[3] = 1;
            return 0;
        }
        pool = hold ? column_piece(hold) : 0;
        for (int j = 0; j < supply; ++j) pool += column_piece(raw[j]);
        search.memo = calloc(COLUMN_CACHE_SIZE, sizeof(ColumnMemo));
        if (!search.memo) return -1;
        column_patterns(&search);
        if (!column_possible(&search, deficit, pool)) {
            stats[1] = search.walk.limit;
            stats[2] = search.trials;
            stats[3] = 1;
            stats[4] = search.memo_hits;
            free(search.memo);
            return 0;
        }
    }
    search.walk.locks = malloc((size_t)depth * 2 * COLUMN_LOCK_CAPACITY * sizeof(LockPath));
    search.walk.cache = calloc(PC_CACHE_SIZE, sizeof(PCCacheEntry));
    if (search.walk.locks && search.walk.cache)
        column_search(&search, board, raw[0], hold, 1, bank, combo, cells, 0, 0, deficit, pool);
    else search.walk.limit = -1;
    free(search.walk.locks);
    free(search.walk.cache);
    free(search.memo);
    stats[0] = search.walk.nodes;
    stats[1] = search.walk.limit;
    stats[2] = search.trials;
    stats[3] = search.rejected;
    stats[4] = search.memo_hits;
    stats[5] = search.walk.best_value;
    stats[6] = search.accepted;
    if (search.walk.limit < 0) return -1;
    if (search.walk.best_value < 0) return 0;
    for (int i = 0; i < depth; ++i) {
        const ColumnLock* item = &search.best[i];
        memcpy(moves + 5 * i, item->step.move, sizeof(item->step.move));
        memcpy(keys + LOCK_MAX_KEYS * i, item->step.keys, sizeof(item->step.keys));
        memcpy(effects + 5 * i, item->step.effects, sizeof(item->step.effects));
        memcpy(boards + BOARD_ROWS * i, item->board, sizeof(item->board));
        holds[i] = item->hold;
    }
    return depth;
}

int column_pc_solve_c(const uint16_t* board, const int32_t* raw, int supply, int hold,
                      int bank, int combo, int depth, int max_holes, int64_t max_nodes,
                      double seconds, int64_t threshold, bool use_columns, int64_t* stats,
                      int8_t* moves, int8_t* keys, int32_t* effects,
                      uint16_t* boards, int8_t* holds) {
    return column_pc_solve_impl(board, raw, supply, hold, bank, combo, depth, max_holes,
                                max_nodes, seconds, threshold, use_columns, false, stats,
                                moves, keys, effects, boards, holds);
}

int column_pc_wild_solve_c(const uint16_t* board, const int32_t* raw, int supply, int hold,
                           int bank, int combo, int depth, int max_holes, int64_t max_nodes,
                           double seconds, int64_t threshold, bool use_columns, int64_t* stats,
                           int8_t* moves, int8_t* keys, int32_t* effects,
                           uint16_t* boards, int8_t* holds) {
    return column_pc_solve_impl(board, raw, supply, hold, bank, combo, depth, max_holes,
                                max_nodes, seconds, threshold, use_columns, true, stats,
                                moves, keys, effects, boards, holds);
}
