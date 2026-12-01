#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

enum {
    RiskHorizon = 8,
    RiskCapacity = SURVIVAL_LOCK_CAPACITY + BOARD_COLS,
    RiskCacheSize = 1 << 18,
};

typedef struct {
    uint64_t hash;
    uint16_t board[BOARD_ROWS];
    uint8_t frame, hold, kept, solved;
} RiskMemo;

typedef struct {
    RiskMemo* memo;
    LockPath* locks;
    const int32_t* raw;
    uint8_t use_bound;
    uint8_t horizon;
    int max_holes;
    uint8_t status;
    uint64_t nodes, states, cache_hits;
    double stop;
} RiskSearch;

static uint64_t risk_hash(const uint16_t* rows, int frame, int hold) {
    uint64_t first = 0x9e3779b97f4a7c15ULL + frame * 8 + hold;
    uint64_t second = 0x27d4eb2f165667c5ULL;
    for (int r = 0; r < BOARD_ROWS; r += 8) {
        uint64_t a, b;
        memcpy(&a, rows + r, sizeof(a));
        memcpy(&b, rows + r + 4, sizeof(b));
        first = (first ^ a) * 0xbf58476d1ce4e5b9ULL;
        second = (second ^ b) * 0x94d049bb133111ebULL;
    }
    uint64_t hash = first ^ second;
    hash ^= hash >> 33;
    hash *= 0xc2b2ae3d27d4eb4fULL;
    return hash ^ (hash >> 29);
}

static bool risk_memo_match(const RiskMemo* slot, uint64_t hash, const uint16_t* board,
                            int ply, int hold) {
    return slot->solved && slot->hash == hash && slot->frame == ply &&
           slot->hold == hold && memcmp(slot->board, board, sizeof(slot->board)) == 0;
}

static int risk_after(uint16_t* after, const uint16_t* board, int piece,
                      const LockPath* path) {
    const PieceOrientation* ori = &B2B_PIECES[piece].orientations[path->rotation];
    int left = path->norm_col;
    int top = path->landing_row + ori->min_row;
    uint16_t shape = ori->shape_key;
    int end = path->landing_row + ori->max_row;
    int full[4];
    int count = 0;
    memcpy(after, board, BOARD_ROWS * sizeof(*after));
    for (int r = top; r <= end; r++, shape >>= 4) {
        after[r] |= (shape & 15) << left;
        if (after[r] == 1023) full[count++] = r;
    }
    int cleared = 0;
    while (cleared < count) {
        int r = full[cleared];
        memmove(after + 1, after, r * sizeof(*after));
        after[0] = 0;
        cleared++;
    }
    return count;
}

static bool risk_keep(int clear, int spin, int remaining) {
    return clear == 0 || clear == 4 || spin != SPIN_NONE || remaining == 0;
}

static bool risk_hole_cap(const uint16_t* board, int top, int needed) {
    uint16_t reach[BOARD_ROWS] = {0};
    reach[top] = 1023 ^ board[top];
    uint64_t pending = 1ULL << top;
    while (pending) {
        int r = __builtin_ctzll(pending);
        pending &= pending - 1;
        uint16_t reached = reach[r];
        uint16_t open = 1023 ^ board[r];
        uint16_t left = open, right = open, x = reached, y = reached;
        for (int shift = 1; shift < BOARD_COLS; shift *= 2) {
            x |= (x << shift) & left;
            y |= (y >> shift) & right;
            left &= left << shift;
            right &= right >> shift;
        }
        uint16_t spread = x | y;
        needed -= __builtin_popcount(spread ^ reached);
        if (needed <= 0) return true;
        reach[r] = spread;
        for (int d = -1; d <= 1; d += 2) {
            int nr = r + d;
            if (nr < top || nr >= BOARD_ROWS) continue;
            uint16_t more = spread & ~(board[nr] | reach[nr]);
            if (!more) continue;
            needed -= __builtin_popcount(more);
            if (needed <= 0) return true;
            reach[nr] |= more;
            pending |= 1ULL << nr;
        }
    }
    return false;
}

static bool risk_alive(const uint16_t* board, int cells, int holes) {
    if (spawn_envelope_blocked_c(board)) return false;
    int height = max_stack_height_c(board, BOARD_ROWS);
    if (height >= DEATH_HEIGHT_CAP) return false;
    int needed = height * BOARD_COLS - cells - holes;
    if (needed <= 0) return true;
    int top = BOARD_ROWS - height;
    needed -= __builtin_popcount(1023 ^ board[top]);
    return needed <= 0 || risk_hole_cap(board, top, needed);
}

static bool risk_unbounded_pose(const uint16_t* board, int cells, int piece, int holes) {
    const PieceOrientation* orientations = B2B_PIECES[piece].orientations;
    int surface = BOARD_ROWS - max_stack_height_c(board, BOARD_ROWS);
    for (int rot = 0; rot < 4; ++rot) {
        const PieceOrientation* ori = &orientations[rot];
        int width = ori->max_col - ori->min_col + 1;
        int thickness = ori->max_row - ori->min_row + 1;
        int first = surface > thickness ? surface - thickness : 0;
        int end = BOARD_ROWS - thickness;
        uint16_t fit[BOARD_ROWS + 1] = {0};
        uint16_t columns = (1u << (BOARD_COLS - width + 1)) - 1;
        for (int r = first > 0 ? first - 1 : 0; r <= end; ++r) {
            uint16_t valid = columns;
            unsigned shape = ori->shape_key;
            for (int j = 0; j < thickness; ++j, shape >>= 4) {
                int footprint = shape & 15;
                while (footprint) {
                    int c = __builtin_ctz(footprint);
                    footprint &= footprint - 1;
                    valid &= ~(board[r + j] >> c);
                }
            }
            fit[r] = valid;
        }
        for (int r = first; r <= end; ++r) {
            uint16_t landing = fit[r] & ~fit[r + 1];
            while (landing) {
                int c = __builtin_ctz(landing);
                landing &= landing - 1;
                LockPath lock = {rot, c, r - ori->min_row, SPIN_NONE, 0, {0}};
                int spin = SPIN_NONE;
                int base_r = r - ori->min_row, base_c = c - ori->min_col;
                if (piece == PIECE_T)
                    spin = detect_t_spin(board, BOARD_ROWS, base_r, base_c, rot, 4);
                else if ((r == 0 || !(fit[r - 1] & (1u << c))) &&
                         !(fit[r] & ((1u << (c + 1)) | ((1u << c) >> 1))))
                    spin = SPIN_ALL_MINI;
                uint16_t child[BOARD_ROWS];
                int clears = risk_after(child, board, piece, &lock);
                int remain = cells + 4 - BOARD_COLS * clears;
                if (risk_keep(clears, spin, remain) && risk_alive(child, remain, holes))
                    return true;
            }
        }
    }
    return false;
}

static bool risk_expired(RiskSearch* work) {
    if (omp_get_wtime() >= work->stop) work->status = 3;
    return work->status != 0;
}

static bool risk_final(RiskSearch* work, const uint16_t* board, int cells,
                       int piece, bool swap, int ply) {
    LockPath* moves = work->locks + ply * RiskCapacity;
    if (work->use_bound && !risk_unbounded_pose(board, cells, piece, work->max_holes))
        return false;
    int n = survival_lock_paths(board, piece, swap, moves);
    if (n < 0) {
        work->status = 2;
        return false;
    }
    for (int i = 0; i < n; ++i) {
        ++work->nodes;
        uint16_t child[BOARD_ROWS];
        int clears = risk_after(child, board, piece, &moves[i]);
        int remain = cells + 4 - BOARD_COLS * clears;
        if (risk_keep(clears, moves[i].spin, remain) &&
            risk_alive(child, remain, work->max_holes)) return true;
    }
    return false;
}

static uint8_t risk_paths(RiskSearch* work, const uint16_t* board, int cells,
                          int hold, int ply, uint8_t target) {
    if (risk_expired(work)) return 0;
    ++work->states;
    uint64_t hash = risk_hash(board, ply, hold);
    RiskMemo* slot = &work->memo[hash & (RiskCacheSize - 1)];
    uint8_t kept = 0, solved = 0;
    if (risk_memo_match(slot, hash, board, ply, hold)) {
        ++work->cache_hits;
        kept = slot->kept;
        solved = slot->solved;
    }
    if (!(target & ~solved)) return kept & target;
    uint8_t missing = target & ~solved;
    uint8_t open = missing;
    if (ply + 1 == work->horizon) {
        if (risk_final(work, board, cells, hold, true, ply)) {
            kept |= open;
        } else {
            for (int active = 1; active <= 7 && !work->status; active++) {
                uint8_t bit = 1 << (active - 1);
                if ((open & bit) && risk_final(work, board, cells, active, false, ply))
                    kept |= bit;
            }
        }
    } else {
        int active = work->raw[ply];
        for (int swap = 0; swap <= 1 && open; ++swap) {
            if (swap && hold == active) continue;
            int piece = swap ? hold : active;
            int next_hold = swap ? active : hold;
            LockPath* paths = work->locks + ply * RiskCapacity;
            int n = survival_lock_paths(board, piece, swap, paths);
            if (n < 0) {
                work->status = 2;
                return 0;
            }
            for (int i = 0; i < n && open; ++i) {
                ++work->nodes;
                uint16_t child[BOARD_ROWS];
                int clears = risk_after(child, board, piece, &paths[i]);
                int remain = cells + 4 - BOARD_COLS * clears;
                if (!risk_keep(clears, paths[i].spin, remain) ||
                    !risk_alive(child, remain, work->max_holes)) continue;
                uint8_t added = risk_paths(work, child, remain, next_hold, ply+1, open);
                if (work->status) return 0;
                kept |= added;
                open &= ~added;
            }
        }
    }
    if (work->status) return 0;
    *slot = (RiskMemo){.hash=hash, .frame=ply, .hold=hold, .kept=kept,
                       .solved=solved | missing};
    memcpy(slot->board, board, sizeof(slot->board));
    return kept & target;
}

/* Counts use the public prefix; final-piece worlds are solved jointly. */
int forced_risk_keep_c(const uint16_t* board, const int32_t* raw, int known,
                      int hold, int target, int holes, int use_bound, double seconds,
                      uint64_t* counts) {
    memset(counts, 0, 4 * sizeof(*counts));
    if (known < 1 || known >= RiskHorizon || hold < 1 || hold > 7 ||
        target < 1 || target > 127 || holes < 0 || holes > 400 ||
        !isfinite(seconds) || seconds <= 0) return -1;
    for (int i = 0; i < known; i++) if (raw[i] < 1 || raw[i] > 7) return -1;
    if (!b2b_initialized) b2b_init_pieces();
    int cells = 0;
    for (int r = 0; r < BOARD_ROWS; r++) {
        if (board[r] >= 1023) return -1;
        cells += __builtin_popcount(board[r]);
    }
    if (!risk_alive(board, cells, holes)) return -1;
    RiskSearch work = {.raw = raw, .use_bound = use_bound, .horizon = known + 1, .max_holes = holes,
        .stop = omp_get_wtime() + seconds};
    work.locks = malloc((known + 1) * RiskCapacity * sizeof(*work.locks));
    work.memo = calloc(RiskCacheSize, sizeof(*work.memo));
    if (!work.locks || !work.memo) work.status = 2;
    uint8_t keep = work.status ? 0 : risk_paths(&work, board, cells, hold, 0, target);
    risk_expired(&work);
    counts[0] = work.nodes;
    counts[1] = work.states;
    counts[2] = work.cache_hits;
    counts[3] = work.status == 0 ? keep : 0;
    free(work.locks);
    free(work.memo);
    return work.status == 2 ? -1 : work.status;
}

/* Compare geometry and preservation against the production move-and-score kernel. */
int forced_risk_move_parity_c(const uint16_t* board, int active, int hold) {
    if (active < 1 || active > 7 || hold < 1 || hold > 7) return -1;
    b2b_init_pieces();
    int cells = 0;
    for (int r = 0; r < BOARD_ROWS; ++r) {
        if (board[r] >= 1023) return -1;
        cells += __builtin_popcount(board[r]);
    }
    LockPath* moves = malloc(RiskCapacity * sizeof(*moves));
    if (!moves) return -1;
    int checked = 0;
    for (int swap = 0; swap <= 1; ++swap) {
        int piece = swap ? hold : active;
        int n = survival_lock_paths(board, piece, swap, moves);
        if (n < 0) { checked = -1; break; }
        int status = 0;
        for (int i = 0; i < n; ++i) {
            const LockPath* m = &moves[i];
            uint16_t after[BOARD_ROWS], ref[BOARD_ROWS];
            int clear = risk_after(after, board, piece, m);
            int remain = cells + 4 - BOARD_COLS * clear;
            memcpy(ref, board, sizeof(ref));
            int ref_clear, ref_bank, ref_combo;
            float ref_attack;
            b2b_lock_score_c(ref, BOARD_ROWS, piece, m->rotation, m->norm_col,
                             m->landing_row, m->spin, 3, 0, &ref_clear, &ref_attack,
                             &ref_bank, &ref_combo);
            if (clear != ref_clear || memcmp(after, ref, sizeof(ref)) ||
                risk_keep(clear, m->spin, remain) != (ref_bank >= 3)) {
                status = -2;
                break;
            }
            int exact_holes = count_enclosed_cells(ref, max_stack_height_c(ref, BOARD_ROWS));
            for (int cap = 0; cap <= 55; cap += 5) {
                bool alive = exact_holes <= cap && !board_topped_out(ref, BOARD_ROWS);
                if (risk_alive(after, remain, cap) != alive) status = -3;
            }
            if (status) break;
            ++checked;
        }
        if (status) { checked = status; break; }
    }
    free(moves);
    return checked;
}
