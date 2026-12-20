#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>

#include "lock_paths.h"
#include "residuals.h"


// ============================================================
// Constants
// ============================================================

#define BOARD_ROWS 40
#define VISIBLE_ROWS 20
#define BOARD_COLS 10
#define ROTATIONS 4

// Spawn / top-out geometry (matches PyTetrisEnv): pieces spawn at row SPAWN_ROW just above the
// 20-visible field; top-out = the piece-agnostic 7-cell spawn box (rows 17-18) is blocked OR a
// column reaches DEATH_HEIGHT_CAP. HEIGHT_REF is the beam's height-gradient anchor (= death
// height). NET_ROWS is the model-visible slice (bottom 24) emitted to the net.
#define SPAWN_ROW 17
#define DEATH_HEIGHT_CAP 35
#define PERFECT_CLEAR_ATTACK 5
#define HEIGHT_REF 22
#define NET_ROWS 24
#define SPIN_STATES 2

// 4-wide: columns 0-2 and 7-9 held filled to the tallest height that never tops out.
// PyTetrisEnv mirrors both constants as FOUR_WIDE_WALL_COLS / FOUR_WIDE_WALL_HEIGHT.
#define FOUR_WIDE_WALL_MASK 0x0387u
#define FOUR_WIDE_WALL_HEIGHT (DEATH_HEIGHT_CAP - 1)

// Keys (same as pathfinder.c / Moves.py)
#define KEY_START 0
#define KEY_HOLD 1
#define KEY_TAP_LEFT 2
#define KEY_TAP_RIGHT 3
#define KEY_DAS_LEFT 4
#define KEY_DAS_RIGHT 5
#define KEY_CLOCKWISE 6
#define KEY_ANTICLOCKWISE 7
#define KEY_ROTATE_180 8
#define KEY_SOFT_DROP 9
#define KEY_HARD_DROP 10
#define KEY_PAD 11

// Piece Types
#define PIECE_N 0
#define PIECE_I 1
#define PIECE_J 2
#define PIECE_L 3
#define PIECE_O 4
#define PIECE_S 5
#define PIECE_T 6
#define PIECE_Z 7

// Spin types (matching Scorer.py Spins enum)
#define SPIN_NONE 0
#define SPIN_T_MINI 1
#define SPIN_T_FULL 2
#define SPIN_ALL_MINI 3

// Garbage row marker: bit 10 set on a uint16_t row means the row is
// simulated garbage during search - it is treated as occupied but
// cannot be cleared by clear_lines().
#define GARB_ROW_MARKER (1u << 10)  // 0x0400

// BFS limits
#define BFS_QUEUE_CAPACITY 8192
#define BFS_STATE_SPACE (BOARD_ROWS * BOARD_COLS * ROTATIONS)

// Placement limits
#define MAX_PLACEMENTS 512

// Beam search limits
#define MAX_BEAM_WIDTH 2048
#define MAX_SEARCH_DEPTH 16

// ============================================================
// Piece / Orientation structures (same as pathfinder.c)
// ============================================================

typedef struct {
    uint16_t row_masks[4];
    int min_col;
    int max_col;
    int min_row;
    int max_row;
    int row_offsets[4];
    // row_masks shifted to the bounding box origin, 4 bits per row. Equal shape_key means
    // identical cells once anchored: I/S/Z rot r == rot r+2, all four O rotations.
    uint16_t shape_key;
} PieceOrientation;

typedef struct {
    PieceOrientation orientations[4];
} PieceDef;

// BFS state tracking (for internal placement finder)
typedef struct {
    int16_t parent;
    int8_t last_move;
    int16_t depth;
    int8_t delta_r;
    int8_t delta_row;
    int8_t delta_col;
} BFSStateMeta;

typedef union {
    BFSStateMeta legacy[BFS_STATE_SPACE];
    LockPath exact[MAX_PLACEMENTS];
} BeamRootPaths;

typedef struct {
    bool exact_locks;
    bool keep_bank;
    int max_holes;
} BeamOptions;

// A single placement result from the internal BFS
typedef struct {
    int rot;
    int col;
    int landing_row;
    int spin_type;      // SPIN_NONE, SPIN_T_MINI, SPIN_T_FULL, SPIN_ALL_MINI
    int delta_r;        // Rotation delta (for scorer logic)
    int delta_loc_sum;  // abs(delta_row) + abs(delta_col) for T-spin mini/full distinction
    int bfs_state;      // BFS state index (for key sequence reconstruction)
} Placement;

// Search state for beam search
typedef struct {
    uint16_t board[BOARD_ROWS];
    int8_t col_heights[BOARD_COLS];  // Cached per-column top-filled height
    int b2b;
    int combo;
    float total_attack;
    int pieces_placed;         // Pieces placed along this search path (for APP denom)
    int rows_cleared;          // Lines cleared along this search path
    int chain_ramp;            // sum of combo index over b2b-maintaining clears that continued a combo along this path
    int preview_combo_uplift, preview_perfect_clears, preview_t_clears, preview_t_waste;
    int hold_piece;
    int next_queue_idx;
    int depth0_placement_idx;  // Which placement was chosen at depth 0 (for output)
    int garbage_remaining;   // Simulated garbage rows not yet pushed
    int garbage_timer;       // Ticks until next garbage push (decremented on non-clear)
    float garbage_prevented; // Cumulative garbage lines kept off the board along this path:
                             // counted only when the front of the queue was about to push
                             // (timer <= 0) and the move either cancelled the lines or
                             // blocked the push by clearing.
    uint8_t bag_seen;        // Bitmask of pieces consumed from current 7-bag (bits 1-7)
    uint8_t unlicensed_cash; // D_cash at parent.combo<0: exclude this lock's A from APP
    float parent_avg_height; // Parent skyline mean; used for W_AVG_HEIGHT iff unlicensed_cash
    float unlicensed_cash_A; // This lock's attack iff unlicensed_cash, else 0
    float score;
    uint64_t sort_hash;      // state_hash cached at insert; sole tiebreak key for the
                             // deterministic beam sort (so parallel append order can't
                             // change which states survive).
} SearchState;

// Fully recompute col heights by scanning every column.  O(BOARD_COLS * board_height).
static inline void compute_col_heights_full(const uint16_t* board, int board_height,
                                            int8_t* out_heights) {
    for (int c = 0; c < BOARD_COLS; c++) {
        out_heights[c] = 0;
        uint16_t bit = (uint16_t)(1u << c);
        for (int r = 0; r < board_height; r++) {
            if (board[r] & bit) { out_heights[c] = (int8_t)(board_height - r); break; }
        }
    }
}

static inline float mean_col_heights(const int8_t* heights) {
    int sum = 0;
    for (int c = 0; c < BOARD_COLS; c++) sum += heights[c];
    return (float)sum / (float)BOARD_COLS;
}

// U := D_cash && parent.combo<0. D_cash := clear && spin==NONE && (tetris || PC).
// Must be written on every emit; SearchState is not memset.
static inline void latch_unlicensed_cash(SearchState* s, int clears, int spin_type,
                                         bool perfect_clear, int parent_combo,
                                         float parent_avg_height, float this_attack) {
    bool d_cash = (clears > 0) && (spin_type == SPIN_NONE)
                  && (clears == 4 || perfect_clear);
    s->unlicensed_cash = (d_cash && parent_combo < 0) ? 1 : 0;
    s->parent_avg_height = parent_avg_height;
    s->unlicensed_cash_A = s->unlicensed_cash ? this_attack : 0.0f;
}

// Top-out, shared by the env/MCTS/beam: the piece-agnostic 7-cell spawn box is blocked
// (row 17 cols 3-5 = 0x38, row 18 cols 3-6 = 0x78), or the tallest column hits the cap.
static inline bool spawn_envelope_blocked_c(const uint16_t* board) {
    return (board[SPAWN_ROW] & 0x38) || (board[SPAWN_ROW + 1] & 0x78);
}

static inline int max_stack_height_c(const uint16_t* board, int board_height) {
    for (int r = 0; r < board_height; r++) if (board[r]) return board_height - r;
    return 0;
}

static inline bool board_topped_out(const uint16_t* board, int board_height) {
    return spawn_envelope_blocked_c(board)
           || max_stack_height_c(board, board_height) >= DEATH_HEIGHT_CAP;
}

// Cheap pre-prune: a placement that tops out (spawn box blocked or a column at the cap) is
// unconditionally worse than any alternative; skip it before paying for compute_board_stats.
static inline bool placement_is_dead(const SearchState* s, int board_height) {
    int mh = 0;
    for (int c = 0; c < BOARD_COLS; c++) {
        if (s->col_heights[c] > mh) mh = s->col_heights[c];
    }
    return spawn_envelope_blocked_c(s->board)
           || (mh + s->garbage_remaining) >= DEATH_HEIGHT_CAP;
}

// ============================================================
// Zobrist hashing for beam-state dedupe
//
// Two beam states that share (board, b2b, combo, hold, next_queue_idx,
// bag_seen, garbage_remaining, garbage_timer) have identical future
// subtrees - expanding both is pure waste.  Dedupe keeps the higher-
// scored path and drops the other.
// ============================================================

#define Z_B2B_SLOTS      64
#define Z_COMBO_SLOTS    64
#define Z_HOLD_SLOTS     8
#define Z_QIDX_SLOTS     32
#define Z_BAG_SLOTS      256
#define Z_GARB_REM_SLOTS 64
#define Z_GARB_T_SLOTS   32

static uint64_t Z_BOARD[BOARD_ROWS][BOARD_COLS];
static uint64_t Z_GARB_ROW[BOARD_ROWS];
static uint64_t Z_B2B[Z_B2B_SLOTS];
static uint64_t Z_COMBO[Z_COMBO_SLOTS];
static uint64_t Z_HOLD[Z_HOLD_SLOTS];
static uint64_t Z_QIDX[Z_QIDX_SLOTS];
static uint64_t Z_BAG[Z_BAG_SLOTS];
static uint64_t Z_GARB_REM[Z_GARB_REM_SLOTS];
static uint64_t Z_GARB_T[Z_GARB_T_SLOTS];
static bool zobrist_initialized = false;

static inline uint64_t splitmix64(uint64_t* x) {
    *x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void zobrist_init(void) {
    uint64_t s = 0xb2bc0de51ce5eedULL;
    for (int r = 0; r < BOARD_ROWS; r++)
        for (int c = 0; c < BOARD_COLS; c++) Z_BOARD[r][c] = splitmix64(&s);
    for (int r = 0; r < BOARD_ROWS; r++) Z_GARB_ROW[r] = splitmix64(&s);
    for (int i = 0; i < Z_B2B_SLOTS; i++)      Z_B2B[i] = splitmix64(&s);
    for (int i = 0; i < Z_COMBO_SLOTS; i++)    Z_COMBO[i] = splitmix64(&s);
    for (int i = 0; i < Z_HOLD_SLOTS; i++)     Z_HOLD[i] = splitmix64(&s);
    for (int i = 0; i < Z_QIDX_SLOTS; i++)     Z_QIDX[i] = splitmix64(&s);
    for (int i = 0; i < Z_BAG_SLOTS; i++)      Z_BAG[i] = splitmix64(&s);
    for (int i = 0; i < Z_GARB_REM_SLOTS; i++) Z_GARB_REM[i] = splitmix64(&s);
    for (int i = 0; i < Z_GARB_T_SLOTS; i++)   Z_GARB_T[i] = splitmix64(&s);
    zobrist_initialized = true;
}

static inline uint64_t state_hash_rows(const uint16_t* board, int board_height,
                                       int b2b, int combo, int hold_piece,
                                       int next_queue_idx, uint8_t bag_seen,
                                       int garbage_remaining, int garbage_timer) {
    uint64_t h = 0;
    for (int r = 0; r < board_height; r++) {
        uint16_t row = board[r];
        uint16_t play = (uint16_t)(row & ((1u << BOARD_COLS) - 1u));
        while (play) {
            int c = __builtin_ctz(play);
            h ^= Z_BOARD[r][c];
            play &= (uint16_t)(play - 1);
        }
        if (row & GARB_ROW_MARKER) h ^= Z_GARB_ROW[r];
    }
    int b2b_i = (b2b < 0) ? (Z_B2B_SLOTS - 1) : (b2b % (Z_B2B_SLOTS - 1));
    int combo_i = (combo < 0) ? (Z_COMBO_SLOTS - 1) : (combo % (Z_COMBO_SLOTS - 1));
    h ^= Z_B2B[b2b_i];
    h ^= Z_COMBO[combo_i];
    h ^= Z_HOLD[hold_piece & (Z_HOLD_SLOTS - 1)];
    h ^= Z_QIDX[next_queue_idx & (Z_QIDX_SLOTS - 1)];
    h ^= Z_BAG[bag_seen];
    int gr_i = (garbage_remaining < 0) ? 0
             : (garbage_remaining >= Z_GARB_REM_SLOTS ? (Z_GARB_REM_SLOTS - 1) : garbage_remaining);
    int gt_i = (garbage_timer < 0) ? 0
             : (garbage_timer >= Z_GARB_T_SLOTS ? (Z_GARB_T_SLOTS - 1) : garbage_timer);
    h ^= Z_GARB_REM[gr_i];
    h ^= Z_GARB_T[gt_i];
    return h;
}

// ============================================================
// Bag Tracking Helpers (for speculative search beyond known queue)
// ============================================================

// Update bag tracking when a piece is consumed.
// Returns the new bag_seen bitmask.
// When all 7 pieces (PIECE_I=1 through PIECE_Z=7) have been consumed,
// resets to 0 to represent a fresh bag.
static uint8_t bag_consume_piece(uint8_t bag_seen, int piece_type) {
    bag_seen |= (uint8_t)(1 << piece_type);
    // Bits 1-7 all set = 0xFE means all 7 pieces consumed
    if ((bag_seen & 0xFE) == 0xFE) bag_seen = 0;
    return bag_seen;
}

// Get the remaining pieces in the current bag.
// Writes piece types to out_pieces[], returns count.
static int bag_get_remaining(uint8_t bag_seen, int* out_pieces) {
    int count = 0;
    for (int p = PIECE_I; p <= PIECE_Z; p++) {
        if (!(bag_seen & (1 << p))) out_pieces[count++] = p;
    }
    return count;
}

static inline uint64_t state_hash(const SearchState* s, int board_height) {
    return state_hash_rows(s->board, board_height,
                           s->b2b, s->combo, s->hold_piece,
                           s->next_queue_idx, s->bag_seen,
                           s->garbage_remaining, s->garbage_timer);
}

// Transposition-cache hash: state_hash plus the path-dependent fields that feed
// evaluate_state, and the queue the cached score was computed against.
// Digest of this call's queue contents, which state_hash does not cover and the TT
// outlives. Written once in the single-threaded prologue, read-only under OpenMP.
static uint64_t g_queue_digest = 0;

static void set_queue_digest(const int* queue, int queue_len) {
    uint64_t h = 0x1d8e4e27c47d124fULL ^ (uint64_t)(uint32_t)queue_len;
    for (int i = 0; i < queue_len; i++) {
        uint64_t x = h ^ (uint64_t)(uint32_t)queue[i];
        h = splitmix64(&x);
    }
    g_queue_digest = h;
}

static inline uint64_t tt_hash(const SearchState* s, int board_height) {
    uint64_t h = state_hash(s, board_height);
    union { float f; uint32_t u; } a, gp;
    a.f = s->total_attack;
    gp.f = s->garbage_prevented;
    h ^= (uint64_t)a.u * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)gp.u * 0x517cc1b727220a95ULL;
    h ^= (uint64_t)s->unlicensed_cash * 0x9e3779b97f4a7c15ULL;
    union { float f; uint32_t u; } ua, ph;
    ua.f = s->unlicensed_cash_A;
    ph.f = s->parent_avg_height;
    h ^= (uint64_t)ua.u * 0x517cc1b727220a95ULL;
    h ^= (uint64_t)ph.u * 0x9e3779b97f4a7c15ULL;
    // pieces_placed is the W_APP denominator, so it feeds the score and belongs in the key.
    h ^= (uint64_t)(uint32_t)s->pieces_placed * 0x517cc1b727220a95ULL;
    // chain_ramp is path-cumulative and feeds the score through W_EXEC_RAMP.
    h ^= (uint64_t)(uint32_t)s->chain_ramp * 0x9e3779b97f4a7c15ULL;
    h ^= g_queue_digest;
    return h;
}

// ── Cross-call transposition cache ───────────────────────────
// Caches leaf evaluate_state scores across successive b2b_search_c calls.
// Entries older than TT_GENERATION_EXPIRY generations are treated as misses.
#define TT_SIZE (1u << 16)
#define TT_MASK (TT_SIZE - 1u)
#define TT_GENERATION_EXPIRY 4u

typedef struct {
    uint64_t hash;
    float    score;
    uint32_t generation;
} TTEntry;

static TTEntry g_tt[TT_SIZE];
static uint32_t g_tt_generation = 0;
static bool g_tt_initialized = false;

static inline void tt_reset(void) {
    memset(g_tt, 0, sizeof(g_tt));
    g_tt_generation = 1;
    g_tt_initialized = true;
}

static inline void tt_new_generation(void) {
    if (!g_tt_initialized) { tt_reset(); return; }
    g_tt_generation++;
}

// ============================================================
// Globals (static to this translation unit)
// ============================================================

static PieceDef B2B_PIECES[8];
static bool b2b_initialized = false;

// Kick tables: [from_rot][to_rot][kick_index][0=row, 1=col]
static int8_t B2B_KICKS[4][4][5][2];
static int8_t B2B_I_KICKS[4][4][5][2];

// Heuristic weights - hand-designed, bounded, survival-first.
// Rationale is documented at each use site in evaluate_state().
//
// Scale discipline:
//   - Instant-death: -1e6 (inviolable).
//   - Near-death cliff: -5000..-10000 (dominates any achievable positive reward).
static const int   NEAR_DEATH_ZONE   = 4;        // rows from the death line where the cliff fires
static float W_NEAR_DEATH      = 5000.0f;  // per row of slack inside the zone
static float W_HEIGHT_QUARTIC  = 80.0f;    // -W * h_ratio^4
static float W_AVG_HEIGHT      = 40.0f;    // -W * avg_height (mean column height)
static float W_BUMPINESS       = 1.0f;

static float W_HOLES           = 6.0f;     // * holes (enclosed cavities) * (1 + 0.5h), uncapped
static float W_HOLE_CEILING    = 1.5f;     // * hole_ceiling_weight (buried-hole depth)

// B2B store (W_B2B_LINEAR is the dominant hold/hoarding driver)
static float W_B2B_FLAT        = 5.0f;     // one-shot "b2b active" flag (b2b>=0, incl. starting b2b)
static float W_B2B_SQRT        = 8.0f;     // * sqrt(b2b)
static float W_B2B_LINEAR      = 20.0f;    // * b2b

// Attack realization
static float W_ATTACK_TOTAL    = 1.0f;     // * (total_attack + max(0, leaf_b2b))
static float W_APP             = 100.0f;   // * (total_attack + max(0,b2b)) / pieces_placed
static float W_GARBAGE_PREVENT = 4.0f;     // * garbage_prevented - keep imminent garbage off the board

// Spin-setup structure (b2b-maintaining clear potential)
static float W_IMMOBILE_CLEAR  = 5.0f;     // * sqrt(immobile_clearing_placements)
static float W_IMMOBILE_LINES  = 1.0f;     // * min(immobile_clearable_lines, 8)
static float W_EXEC_RAMP       = 20.0f;    // per b2b-maintaining clear that continues a combo, times its combo index, along the path
static float W_CHAIN[5]        = {0.0f, 0.0f, 40.0f, 100.0f, 180.0f};  // by affordable consecutive spin clears

// ============================================================
// Piece / Kick Initialization (copied from pathfinder.c)
// ============================================================

static void b2b_init_pieces(void) {
    if (b2b_initialized) return;

    memset(B2B_PIECES, 0, sizeof(B2B_PIECES));
    memset(B2B_KICKS, 0, sizeof(B2B_KICKS));
    memset(B2B_I_KICKS, 0, sizeof(B2B_I_KICKS));

    // I Piece
    B2B_PIECES[PIECE_I].orientations[0] = (PieceOrientation){ .row_masks={0, 15, 0, 0}, .min_col=0, .max_col=3, .min_row=1, .max_row=1, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_I].orientations[1] = (PieceOrientation){ .row_masks={4, 4, 4, 4}, .min_col=2, .max_col=2, .min_row=0, .max_row=3, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_I].orientations[2] = (PieceOrientation){ .row_masks={0, 0, 15, 0}, .min_col=0, .max_col=3, .min_row=2, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_I].orientations[3] = (PieceOrientation){ .row_masks={2, 2, 2, 2}, .min_col=1, .max_col=1, .min_row=0, .max_row=3, .row_offsets={0,1,2,3} };

    // J Piece
    B2B_PIECES[PIECE_J].orientations[0] = (PieceOrientation){ .row_masks={1, 7, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_J].orientations[1] = (PieceOrientation){ .row_masks={6, 2, 2, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_J].orientations[2] = (PieceOrientation){ .row_masks={0, 7, 4, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_J].orientations[3] = (PieceOrientation){ .row_masks={2, 2, 3, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // L Piece
    B2B_PIECES[PIECE_L].orientations[0] = (PieceOrientation){ .row_masks={4, 7, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_L].orientations[1] = (PieceOrientation){ .row_masks={2, 2, 6, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_L].orientations[2] = (PieceOrientation){ .row_masks={0, 7, 1, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_L].orientations[3] = (PieceOrientation){ .row_masks={3, 2, 2, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // O Piece
    PieceOrientation o_orient = (PieceOrientation){ .row_masks={6, 6, 0, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    for (int i = 0; i < 4; i++) B2B_PIECES[PIECE_O].orientations[i] = o_orient;

    // S Piece
    B2B_PIECES[PIECE_S].orientations[0] = (PieceOrientation){ .row_masks={6, 3, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_S].orientations[1] = (PieceOrientation){ .row_masks={2, 6, 4, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_S].orientations[2] = (PieceOrientation){ .row_masks={0, 6, 3, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_S].orientations[3] = (PieceOrientation){ .row_masks={1, 3, 2, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // T Piece
    B2B_PIECES[PIECE_T].orientations[0] = (PieceOrientation){ .row_masks={2, 7, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_T].orientations[1] = (PieceOrientation){ .row_masks={2, 6, 2, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_T].orientations[2] = (PieceOrientation){ .row_masks={0, 7, 2, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_T].orientations[3] = (PieceOrientation){ .row_masks={2, 3, 2, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // Z Piece
    B2B_PIECES[PIECE_Z].orientations[0] = (PieceOrientation){ .row_masks={3, 6, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_Z].orientations[1] = (PieceOrientation){ .row_masks={4, 6, 2, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_Z].orientations[2] = (PieceOrientation){ .row_masks={0, 3, 6, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    B2B_PIECES[PIECE_Z].orientations[3] = (PieceOrientation){ .row_masks={2, 3, 1, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // --- Standard Kicks ---
    int8_t k01[4][2] = {{0,-1}, {-1,-1}, {2,0}, {2,-1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[0][1][i][0] = k01[i][0]; B2B_KICKS[0][1][i][1] = k01[i][1]; }

    int8_t k03[4][2] = {{0,1}, {-1,1}, {2,0}, {2,1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[0][3][i][0] = k03[i][0]; B2B_KICKS[0][3][i][1] = k03[i][1]; }

    int8_t k10[4][2] = {{0,1}, {1,1}, {-2,0}, {-2,1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[1][0][i][0] = k10[i][0]; B2B_KICKS[1][0][i][1] = k10[i][1]; }

    int8_t k12[4][2] = {{0,1}, {1,1}, {-2,0}, {-2,1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[1][2][i][0] = k12[i][0]; B2B_KICKS[1][2][i][1] = k12[i][1]; }

    int8_t k21[4][2] = {{0,-1}, {-1,-1}, {2,0}, {2,-1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[2][1][i][0] = k21[i][0]; B2B_KICKS[2][1][i][1] = k21[i][1]; }

    int8_t k23[4][2] = {{0,1}, {-1,1}, {2,0}, {2,1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[2][3][i][0] = k23[i][0]; B2B_KICKS[2][3][i][1] = k23[i][1]; }

    int8_t k30[4][2] = {{0,-1}, {1,-1}, {-2,0}, {-2,-1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[3][0][i][0] = k30[i][0]; B2B_KICKS[3][0][i][1] = k30[i][1]; }

    int8_t k32[4][2] = {{0,-1}, {1,-1}, {-2,0}, {-2,-1}};
    for (int i = 0; i < 4; i++) { B2B_KICKS[3][2][i][0] = k32[i][0]; B2B_KICKS[3][2][i][1] = k32[i][1]; }

    // 180 Standard Kicks
    int8_t k02[5][2] = {{-1,0}, {-1,1}, {-1,-1}, {0,1}, {0,-1}};
    for (int i = 0; i < 5; i++) { B2B_KICKS[0][2][i][0] = k02[i][0]; B2B_KICKS[0][2][i][1] = k02[i][1]; }

    int8_t k13[5][2] = {{0,1}, {-2,1}, {-1,1}, {-2,0}, {-1,0}};
    for (int i = 0; i < 5; i++) { B2B_KICKS[1][3][i][0] = k13[i][0]; B2B_KICKS[1][3][i][1] = k13[i][1]; }

    int8_t k20[5][2] = {{1,0}, {1,-1}, {1,1}, {0,-1}, {0,1}};
    for (int i = 0; i < 5; i++) { B2B_KICKS[2][0][i][0] = k20[i][0]; B2B_KICKS[2][0][i][1] = k20[i][1]; }

    int8_t k31[5][2] = {{0,-1}, {-2,-1}, {-1,-1}, {-2,0}, {-1,0}};
    for (int i = 0; i < 5; i++) { B2B_KICKS[3][1][i][0] = k31[i][0]; B2B_KICKS[3][1][i][1] = k31[i][1]; }

    // --- I Kicks ---
    int8_t ik01[4][2] = {{0,1}, {0,-2}, {1,-2}, {-2,1}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[0][1][i][0] = ik01[i][0]; B2B_I_KICKS[0][1][i][1] = ik01[i][1]; }

    int8_t ik03[4][2] = {{0,-1}, {0,2}, {1,2}, {-2,-1}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[0][3][i][0] = ik03[i][0]; B2B_I_KICKS[0][3][i][1] = ik03[i][1]; }

    int8_t ik10[4][2] = {{0,-1}, {0,2}, {2,-1}, {-1,2}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[1][0][i][0] = ik10[i][0]; B2B_I_KICKS[1][0][i][1] = ik10[i][1]; }

    int8_t ik12[4][2] = {{0,-1}, {0,2}, {-2,-1}, {1,2}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[1][2][i][0] = ik12[i][0]; B2B_I_KICKS[1][2][i][1] = ik12[i][1]; }

    int8_t ik21[4][2] = {{0,-2}, {0,1}, {-1,-2}, {2,1}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[2][1][i][0] = ik21[i][0]; B2B_I_KICKS[2][1][i][1] = ik21[i][1]; }

    int8_t ik23[4][2] = {{0,2}, {0,-1}, {-1,2}, {2,-1}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[2][3][i][0] = ik23[i][0]; B2B_I_KICKS[2][3][i][1] = ik23[i][1]; }

    int8_t ik30[4][2] = {{0,1}, {0,-2}, {2,1}, {-1,-2}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[3][0][i][0] = ik30[i][0]; B2B_I_KICKS[3][0][i][1] = ik30[i][1]; }

    int8_t ik32[4][2] = {{0,1}, {0,-2}, {-2,1}, {1,-2}};
    for (int i = 0; i < 4; i++) { B2B_I_KICKS[3][2][i][0] = ik32[i][0]; B2B_I_KICKS[3][2][i][1] = ik32[i][1]; }

    // 180 I Kicks
    int8_t ik02[5][2] = {{-1,0}, {-1,1}, {-1,-1}, {0,1}, {0,-1}};
    for (int i = 0; i < 5; i++) { B2B_I_KICKS[0][2][i][0] = ik02[i][0]; B2B_I_KICKS[0][2][i][1] = ik02[i][1]; }

    int8_t ik13[5][2] = {{0,1}, {-2,1}, {-1,1}, {-2,0}, {-1,0}};
    for (int i = 0; i < 5; i++) { B2B_I_KICKS[1][3][i][0] = ik13[i][0]; B2B_I_KICKS[1][3][i][1] = ik13[i][1]; }

    int8_t ik20[5][2] = {{1,0}, {1,-1}, {1,1}, {0,-1}, {0,1}};
    for (int i = 0; i < 5; i++) { B2B_I_KICKS[2][0][i][0] = ik20[i][0]; B2B_I_KICKS[2][0][i][1] = ik20[i][1]; }

    int8_t ik31[5][2] = {{0,-1}, {-2,-1}, {-1,-1}, {-2,0}, {-1,0}};
    for (int i = 0; i < 5; i++) { B2B_I_KICKS[3][1][i][0] = ik31[i][0]; B2B_I_KICKS[3][1][i][1] = ik31[i][1]; }

    // shape_key: row_masks shifted to the bounding box origin, packed 4 bits per row.
    for (int p = 0; p < 8; p++) {
        for (int r = 0; r < 4; r++) {
            PieceOrientation* o = &B2B_PIECES[p].orientations[r];
            uint16_t k = 0;
            for (int j = 0; j + o->min_row <= o->max_row && j < 4; j++) {
                k |= (uint16_t)(((o->row_masks[o->min_row + j] >> o->min_col) & 0xF) << (4 * j));
            }
            o->shape_key = k;
        }
    }

    b2b_initialized = true;
}

// ============================================================
// Collision / Movement Helpers (adapted from pathfinder.c)
// ============================================================

static inline uint16_t b2b_shift_row(uint16_t mask, int col) {
    return (uint16_t)(col < 0 ? mask >> -col : mask << col);
}

static int b2b_check_collision(const uint16_t* board_rows, int board_height,
                               int piece_type, int rot, int r, int c) {
    PieceOrientation* ori = &B2B_PIECES[piece_type].orientations[rot];

    if (c + ori->min_col < 0 || c + ori->max_col >= BOARD_COLS) return 1;
    if (r + ori->min_row < 0) return 1;
    if (r + ori->max_row >= board_height) return 1;

    for (int i = 0; i < 4; i++) {
        int board_row = r + i;
        if (board_row < 0 || board_row >= board_height) continue;
        uint16_t mask = ori->row_masks[i];
        uint16_t shifted = b2b_shift_row(mask, c);
        if (board_rows[board_row] & shifted) return 1;
    }
    return 0;
}

static int b2b_hard_drop_row(const uint16_t* board_rows, int board_height,
                             int piece_type, int rot, int r, int c) {
    int curr = r;
    while (!b2b_check_collision(board_rows, board_height, piece_type, rot, curr + 1, c)) {
        curr++;
    }
    return curr;
}

static int b2b_encode_state(int r, int c, int rot, int piece_type) {
    int min_col = B2B_PIECES[piece_type].orientations[rot].min_col;
    int norm_col = c + min_col;
    if (norm_col < 0 || norm_col >= BOARD_COLS) return -1;
    if (r < 0 || r >= BOARD_ROWS) return -1;
    return ((r * BOARD_COLS) + norm_col) * 4 + rot;
}

static void b2b_decode_state(int state, int* r, int* c, int* rot, int piece_type) {
    *rot = state % 4;
    int base = state / 4;
    int norm_col = base % BOARD_COLS;
    *r = base / BOARD_COLS;
    int min_col = B2B_PIECES[piece_type].orientations[*rot].min_col;
    *c = norm_col - min_col;
}

// Incrementally update `out_heights` from a known parent-state's `parent_heights`
// by inspecting only the ≤4 columns touched by the placed piece.  Caller MUST
// only use this when no lines cleared and no garbage was pushed on this step -
// otherwise parent heights are no longer valid and a full rescan is required.
static inline void patch_col_heights_after_place(const int8_t* parent_heights,
                                                 int piece, int rot,
                                                 int landing_row, int col,
                                                 int board_height,
                                                 int8_t* out_heights) {
    memcpy(out_heights, parent_heights, sizeof(int8_t) * BOARD_COLS);
    const PieceOrientation* o = &B2B_PIECES[piece].orientations[rot];
    for (int dr = 0; dr < 4; dr++) {
        uint16_t m = o->row_masks[dr];
        if (!m) continue;
        int abs_r = landing_row + dr;
        int col_height = board_height - abs_r;
        while (m) {
            int dc = __builtin_ctz(m);
            int c = col + dc;
            if (c >= 0 && c < BOARD_COLS && col_height > out_heights[c]) {
                out_heights[c] = (int8_t)col_height;
            }
            m &= (uint16_t)(m - 1);
        }
    }
}

// ============================================================
// Spin Detection (adapted from pathfinder.c + Scorer.py)
// ============================================================

// Returns detailed T-spin type: SPIN_NONE, SPIN_T_MINI, or SPIN_T_FULL
static int detect_t_spin(const uint16_t* board, int board_height,
                         int r, int c, int rot, int delta_loc_sum) {
    // 3-corner rule from Scorer.py
    int corners[4][2] = {{0,0}, {0,2}, {2,2}, {2,0}}; // TL, TR, BR, BL
    bool filled[4];

    for (int i = 0; i < 4; i++) {
        int cr = r + corners[i][0];
        int cc = c + corners[i][1];
        if (cr >= board_height || cc < 0 || cc >= BOARD_COLS || cr < 0) {
            filled[i] = true;
        } else {
            filled[i] = (board[cr] & (1 << cc)) != 0;
        }
    }

    int total_filled = 0;
    for (int i = 0; i < 4; i++) if (filled[i]) total_filled++;
    if (total_filled < 3) return SPIN_NONE;

    // From Scorer.py, the "back" cell is the one missing from the T shape.
    // T orientations (cells in 3x3):
    // Rot 0: [0,1],[1,0],[1,1],[1,2] -> missing edge cell is [2,1] -> back direction is down
    //   Back corners: BL(2,0)=idx3, BR(2,2)=idx2. Front: TL(0,0)=idx0, TR(0,2)=idx1
    // Rot 1: [0,1],[1,1],[1,2],[2,1] -> missing [1,0] -> back is left
    //   Back corners: TL(0,0)=idx0, BL(2,0)=idx3. Front: TR(0,2)=idx1, BR(2,2)=idx2
    // Rot 2: [1,0],[1,1],[1,2],[2,1] -> missing [0,1] -> back is up
    //   Back corners: TL(0,0)=idx0, TR(0,2)=idx1. Front: BL(2,0)=idx3, BR(2,2)=idx2
    // Rot 3: [0,1],[1,0],[1,1],[2,1] -> missing [1,2] -> back is right
    //   Back corners: TR(0,2)=idx1, BR(2,2)=idx2. Front: TL(0,0)=idx0, BL(2,0)=idx3

    int front_filled = 0, back_filled = 0;
    switch (rot) {
        case 0: // front: TL(0), TR(1); back: BR(2), BL(3)
            front_filled = filled[0] + filled[1];
            back_filled = filled[2] + filled[3];
            break;
        case 1: // front: TR(1), BR(2); back: TL(0), BL(3)
            front_filled = filled[1] + filled[2];
            back_filled = filled[0] + filled[3];
            break;
        case 2: // front: BR(2), BL(3); back: TL(0), TR(1)
            front_filled = filled[2] + filled[3];
            back_filled = filled[0] + filled[1];
            break;
        case 3: // front: TL(0), BL(3); back: TR(1), BR(2)
            front_filled = filled[0] + filled[3];
            back_filled = filled[1] + filled[2];
            break;
    }

    if (front_filled == 2 && back_filled >= 1) {
        return SPIN_T_FULL;
    } else if (front_filled == 1 && back_filled == 2) {
        if (delta_loc_sum > 2) {
            return SPIN_T_FULL; // Kicked far enough
        } else {
            return SPIN_T_MINI;
        }
    }
    return SPIN_NONE;
}

// Check immobility for non-T pieces (ALL_MINI detection)
static bool b2b_check_immobility(const uint16_t* board, int board_height,
                                 int piece_type, int rot, int r, int c) {
    int dirs[4][2] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
    for (int i = 0; i < 4; i++) {
        if (!b2b_check_collision(board, board_height, piece_type, rot,
                                 r + dirs[i][0], c + dirs[i][1])) {
            return false;
        }
    }
    return true;
}

// ============================================================
// Board Simulation
// ============================================================

// Lock a piece onto the board bitmask array
static void lock_piece_on_board(uint16_t* board, int board_height,
                                int piece_type, int rot, int r, int c) {
    PieceOrientation* ori = &B2B_PIECES[piece_type].orientations[rot];
    for (int i = 0; i < 4; i++) {
        int board_row = r + i;
        if (board_row < 0 || board_row >= board_height) continue;
        uint16_t mask = ori->row_masks[i];
        if (mask == 0) continue;
        uint16_t shifted = b2b_shift_row(mask, c);
        board[board_row] |= shifted;
    }
}

// Clear full lines, shift rows down. Returns number of lines cleared.
// Rows with GARB_ROW_MARKER set are simulated garbage and are never cleared
// even if all 10 playfield bits are filled.
static int clear_lines(uint16_t* board, int board_height) {
    uint16_t full_row = (1 << BOARD_COLS) - 1; // 0x3FF for 10 cols
    int clears = 0;

    // Iterate bottom-up, shift down when clearing
    int write = board_height - 1;
    for (int read = board_height - 1; read >= 0; read--) {
        if ((board[read] & full_row) == full_row &&
            !(board[read] & GARB_ROW_MARKER)) {
            clears++;
        } else {
            board[write] = board[read];
            write--;
        }
    }
    // Fill remaining top rows with empty
    for (int i = write; i >= 0; i--) {
        board[i] = 0;
    }
    return clears;
}

// Push simulated garbage rows onto the board during search.
// Rows are fully filled (all 10 bits) + GARB_ROW_MARKER so they act as
// unclearable occupied space. Everything above shifts up.
// Returns the number of rows actually pushed (may be less if board would
// overflow and cause instant death).
static int push_simulated_garbage(uint16_t* board, int board_height, int rows) {
    if (rows <= 0) return 0;
    if (rows > board_height) rows = board_height;

    uint16_t garb_row = ((1 << BOARD_COLS) - 1) | GARB_ROW_MARKER;

    // Shift existing rows up by 'rows' positions
    for (int r = 0; r < board_height - rows; r++) {
        board[r] = board[r + rows];
    }
    // Fill bottom 'rows' with garbage
    for (int r = board_height - rows; r < board_height; r++) {
        board[r] = garb_row;
    }
    return rows;
}

// Attack calculation - exact replica of Scorer.py
typedef struct {
    float attack;
    int new_b2b;
    int new_combo;
    bool b2b_maintaining;  // true if this clear kept/started b2b (spin/tetris/PC)
    float surge;
} AttackResult;

static AttackResult compute_attack(int clears, int spin_type, int b2b, int combo,
                                   bool perfect_clear) {
    AttackResult res;
    res.attack = 0;
    res.new_b2b = b2b;
    res.new_combo = combo;
    res.b2b_maintaining = false;
    res.surge = 0;

    if (clears > 0) {
        // B2B tracking
        if (spin_type != SPIN_NONE || clears == 4 || perfect_clear) {
            res.new_b2b = b2b + 1;
            res.b2b_maintaining = true;
        } else {
            // Breaking b2b
            if (b2b >= 4) {
                res.surge = (float)(b2b);
            }
            res.new_b2b = -1;
        }

        res.new_combo = combo + 1;

        // Base attack
        if (perfect_clear) {
            res.attack += PERFECT_CLEAR_ATTACK;
        } else if (spin_type == SPIN_T_FULL) {
            int ts_table[5] = {0, 2, 4, 6, 0};
            res.attack += ts_table[clears < 5 ? clears : 4];
        } else if (spin_type == SPIN_T_MINI) {
            int tm_table[5] = {0, 0, 1, 2, 0};
            res.attack += tm_table[clears < 5 ? clears : 4];
        } else {
            int no_table[5] = {0, 0, 1, 2, 4};
            res.attack += no_table[clears < 5 ? clears : 4];
        }

        // B2B bonus (applied if b2b was > -1 BEFORE this clear)
        if (b2b > -1) {
            res.attack += 1;
        }

        // Combo multiplier
        if (combo > 0) {
            if (res.attack > 0) {
                res.attack = floorf(res.attack * (1.0f + 0.25f * combo));
            } else {
                res.attack = floorf(logf(1.0f + 1.25f * combo));
            }
        }

        // Surge
        res.attack += res.surge;
    } else {
        res.new_combo = -1;
    }

    return res;
}

// ============================================================
// Internal Placement Finder (simplified BFS)
// Returns all unique (rot, col, landing_row, spin) placements.
// For depth 0, also stores BFS state for key sequence reconstruction.
// ============================================================

static int find_placements(const uint16_t* board_rows, int board_height,
                           int piece_type, Placement* out, int max_out,
                           int move_budget, BFSStateMeta* meta_out) {
    if (move_budget < 0) return 0;
    // meta_out may be NULL if we don't need sequence reconstruction (depth > 0)
    static __thread BFSStateMeta meta[BFS_STATE_SPACE];
    static __thread bool visited[BFS_STATE_SPACE];
    static __thread int queue[BFS_QUEUE_CAPACITY];

    for (int i = 0; i < BFS_STATE_SPACE; i++) {
        visited[i] = false;
        meta[i].parent = -1;
    }

    // Spawn position: row=SPAWN_ROW, col=3, rot=0 (just above the visible field)
    int start_r = SPAWN_ROW, start_c = 3, start_rot = 0;
    int start_state = b2b_encode_state(start_r, start_c, start_rot, piece_type);

    if (start_state == -1 ||
        b2b_check_collision(board_rows, board_height, piece_type, start_rot, start_r, start_c)) {
        return 0; // Can't spawn - board is topped out
    }

    int head = 0, tail = 0;
    queue[tail++] = start_state;
    visited[start_state] = true;
    meta[start_state].depth = 0;
    meta[start_state].last_move = KEY_START;
    meta[start_state].delta_r = 0;
    meta[start_state].delta_row = 0;
    meta[start_state].delta_col = 0;

    int num_placements = 0;
    // Emit every placement reachable from the spawn line down; evaluate_state's envelope/cap
    // death prunes the topped-out ones (so no live placement is dropped for the oracle).
    int visible_start = SPAWN_ROW;

    while (head != tail) {
        int curr_state = queue[head++];
        head %= BFS_QUEUE_CAPACITY;

        int r, c, rot;
        b2b_decode_state(curr_state, &r, &c, &rot, piece_type);
        int depth = meta[curr_state].depth;

        // Only emit a placement when this BFS state IS the landing state
        // (the piece can no longer fall from here). Non-landing states will
        // reach their landing via SOFT_DROP, which sets delta_r=0 - matching
        // PyTetrisEnv._move clearing piece.delta_r whenever delta_loc[0]!=0.
        // Rotation-with-kick that directly lands the piece preserves delta_r,
        // correctly identifying canonical T-spins.
        int land_r = b2b_hard_drop_row(board_rows, board_height, piece_type, rot, r, c);

        if (r == land_r && land_r >= visible_start && num_placements < max_out) {
            int spin = SPIN_NONE;
            int delta_r_val = meta[curr_state].delta_r;
            int dloc_sum = abs(meta[curr_state].delta_row) + abs(meta[curr_state].delta_col);

            if (delta_r_val != 0) {
                if (piece_type == PIECE_T) {
                    spin = detect_t_spin(board_rows, board_height, land_r, c, rot, dloc_sum);
                } else {
                    if (b2b_check_immobility(board_rows, board_height, piece_type, rot, land_r, c)) {
                        spin = SPIN_ALL_MINI;
                    }
                }
            }

            // Dedup on occupied cells: equal shape_key at the same normalised anchor and
            // spin type is the same placement.
            const PieceOrientation* ori = &B2B_PIECES[piece_type].orientations[rot];
            int norm_col_k = c + ori->min_col;
            int norm_row_k = land_r + ori->min_row;
            bool dup = false;
            for (int i = 0; i < num_placements; i++) {
                const PieceOrientation* oi = &B2B_PIECES[piece_type].orientations[out[i].rot];
                if (out[i].spin_type == spin &&
                    out[i].col + oi->min_col == norm_col_k &&
                    out[i].landing_row + oi->min_row == norm_row_k &&
                    oi->shape_key == ori->shape_key) {
                    dup = true;
                    break;
                }
            }

            if (!dup) {
                out[num_placements].rot = rot;
                out[num_placements].col = c;
                out[num_placements].landing_row = land_r;
                out[num_placements].spin_type = spin;
                out[num_placements].delta_r = delta_r_val;
                out[num_placements].delta_loc_sum = dloc_sum;
                out[num_placements].bfs_state = curr_state;
                num_placements++;
            }
        }

        // The archived finder has a depth cap of 12. At the key budget a final
        // soft drop may still establish a landing: HARD_DROP replaces it on export.
        if (depth >= 12 || depth > move_budget) continue;

        // Try all 8 moves
        int moves[] = {KEY_TAP_LEFT, KEY_TAP_RIGHT, KEY_DAS_LEFT, KEY_DAS_RIGHT,
                       KEY_CLOCKWISE, KEY_ANTICLOCKWISE, KEY_ROTATE_180, KEY_SOFT_DROP};

        for (int m = 0; m < 8; m++) {
            int key = moves[m];
            if (depth == move_budget && key != KEY_SOFT_DROP) continue;
            int nr = r, nc = c, nrot = rot;
            int dr = 0, drow = 0, dcol = 0;
            bool valid = false;

            if (key == KEY_TAP_LEFT) {
                if (!b2b_check_collision(board_rows, board_height, piece_type, rot, r, c - 1)) {
                    nc--; valid = true; dcol = -1;
                }
            } else if (key == KEY_TAP_RIGHT) {
                if (!b2b_check_collision(board_rows, board_height, piece_type, rot, r, c + 1)) {
                    nc++; valid = true; dcol = 1;
                }
            } else if (key == KEY_DAS_LEFT) {
                int tmp = c;
                while (!b2b_check_collision(board_rows, board_height, piece_type, rot, r, tmp - 1)) tmp--;
                if (tmp != c) { nc = tmp; valid = true; dcol = nc - c; }
            } else if (key == KEY_DAS_RIGHT) {
                int tmp = c;
                while (!b2b_check_collision(board_rows, board_height, piece_type, rot, r, tmp + 1)) tmp++;
                if (tmp != c) { nc = tmp; valid = true; dcol = nc - c; }
            } else if (key == KEY_SOFT_DROP) {
                int tmp = r;
                int max_row = B2B_PIECES[piece_type].orientations[rot].max_row;
                while (!b2b_check_collision(board_rows, board_height, piece_type, rot, tmp + 1, c)) {
                    tmp++;
                    if (tmp + max_row >= board_height - 1) break;
                }
                if (tmp != r) { nr = tmp; valid = true; drow = nr - r; }
            } else {
                // Rotation
                int delta = 0;
                if (key == KEY_CLOCKWISE) delta = 1;
                else if (key == KEY_ANTICLOCKWISE) delta = 3;
                else delta = 2; // ROTATE_180

                int next_rot = (rot + delta) % 4;

                if (!b2b_check_collision(board_rows, board_height, piece_type, next_rot, r, c)) {
                    nrot = next_rot; valid = true;
                    dr = (delta == 3) ? -1 : delta;
                } else {
                    int8_t (*table)[2];
                    if (piece_type == PIECE_I) table = B2B_I_KICKS[rot][next_rot];
                    else table = B2B_KICKS[rot][next_rot];

                    int count = (key == KEY_ROTATE_180) ? 5 : 4;

                    for (int k = 0; k < count; k++) {
                        int kdr = table[k][0];
                        int kdc = table[k][1];
                        if (kdr == 0 && kdc == 0 && count == 5) continue;

                        if (!b2b_check_collision(board_rows, board_height, piece_type,
                                                 next_rot, r + kdr, c + kdc)) {
                            nr = r + kdr; nc = c + kdc; nrot = next_rot;
                            valid = true;
                            dr = (delta == 3) ? -1 : delta;
                            drow = kdr; dcol = kdc;
                            break;
                        }
                    }
                }
            }

            if (valid) {
                int next_s = b2b_encode_state(nr, nc, nrot, piece_type);
                if (next_s != -1 && !visited[next_s]) {
                    visited[next_s] = true;
                    meta[next_s].parent = curr_state;
                    meta[next_s].last_move = key;
                    meta[next_s].depth = depth + 1;
                    meta[next_s].delta_r = dr;
                    meta[next_s].delta_row = drow;
                    meta[next_s].delta_col = dcol;

                    queue[tail++] = next_s;
                    tail %= BFS_QUEUE_CAPACITY;
                }
            }
        }
    }

    // Copy BFS meta if caller wants it (for key sequence reconstruction)
    if (meta_out != NULL) {
        memcpy(meta_out, meta, sizeof(meta));
    }

    return num_placements;
}

// ============================================================
// Heuristic Evaluation
// ============================================================

// Flood-fill reachability from top of board.
// Fills reachable[] with bitmasks indicating which empty cells are reachable
// from the top row via orthogonal movement through empty cells.
//
// `top_filled` is the first non-empty row (board_height if the board is empty).
// Every row above it is wholly empty and 4-connected to row 0, so those rows are
// set to full_mask directly and the BFS seeds at top_filled.
static void compute_reachability(const uint16_t* board, int board_height,
                                  int top_filled, uint16_t* reachable) {
    const uint16_t full_mask = (1 << BOARD_COLS) - 1;
    for (int r = 0; r < top_filled; r++) reachable[r] = full_mask;
    memset(reachable + top_filled, 0,
           sizeof(uint16_t) * (size_t)(board_height - top_filled));
    if (top_filled >= board_height) return;

    int flood_queue[BOARD_ROWS * BOARD_COLS * 2]; // row, col pairs
    int fh = 0, ft = 0;

    for (int c = 0; c < BOARD_COLS; c++) {
        if (!(board[top_filled] & (1 << c))) {
            reachable[top_filled] |= (1 << c);
            flood_queue[ft++] = top_filled;
            flood_queue[ft++] = c;
        }
    }

    while (fh < ft) {
        int r = flood_queue[fh++];
        int c = flood_queue[fh++];

        int dirs[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
        for (int d = 0; d < 4; d++) {
            int nr = r + dirs[d][0];
            int nc = c + dirs[d][1];
            if (nr < 0 || nr >= board_height || nc < 0 || nc >= BOARD_COLS) continue;
            uint16_t bit = (1 << nc);
            if ((board[nr] & bit) || (reachable[nr] & bit)) continue;
            reachable[nr] |= bit;
            flood_queue[ft++] = nr;
            flood_queue[ft++] = nc;
        }
    }
}

static int count_board_enclosed_cells(const uint16_t* board, int board_height, int top) {
    uint16_t reachable[BOARD_ROWS];
    const uint16_t full_row = (1u << BOARD_COLS) - 1;
    compute_reachability(board, board_height, top, reachable);
    int holes = 0;
    for (int r = top; r < board_height; r++)
        holes += __builtin_popcount(full_row & ~(board[r] | reachable[r]));
    return holes;
}

// Count enclosed hole SECTIONS (connected components) using precomputed
// reachability.  A "section" is a maximal 4-connected group of enclosed
// empty cells.
//
// Fewer, larger cavities score lower than many scattered single-cell holes.
static int count_hole_sections(const uint16_t* board,
                               int board_height,
                               const uint16_t* reachable) {
    uint16_t full_mask = (1 << BOARD_COLS) - 1;

    // Build per-row bitmask of hole cells
    uint16_t hole_mask[BOARD_ROWS];
    for (int r = 0; r < board_height; r++) {
        uint16_t empty = (~board[r]) & full_mask;
        hole_mask[r] = empty & (~reachable[r]);
    }

    // Flood-fill BFS to count connected components (4-connected)
    uint16_t visited[BOARD_ROWS];
    memset(visited, 0, sizeof(uint16_t) * board_height);

    // Queue - worst case is every cell on the board
    int queue_r[BOARD_ROWS * BOARD_COLS];
    int queue_c[BOARD_ROWS * BOARD_COLS];

    int sections = 0;
    for (int r = 0; r < board_height; r++) {
        uint16_t remaining = hole_mask[r] & ~visited[r];
        while (remaining) {
            // Pick lowest-set-bit column
            int c = __builtin_ctz(remaining);

            // New connected component - flood fill from (r, c)
            sections++;
            int front = 0, back = 0;
            queue_r[back] = r;
            queue_c[back] = c;
            back++;
            visited[r] |= (uint16_t)(1 << c);

            while (front < back) {
                int cr = queue_r[front];
                int cc = queue_c[front];
                front++;

                // 4 neighbors: up, down, left, right
                const int dr[4] = {-1, 1, 0, 0};
                const int dc[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; d++) {
                    int nr = cr + dr[d];
                    int nc = cc + dc[d];
                    if (nr < 0 || nr >= board_height ||
                        nc < 0 || nc >= BOARD_COLS) continue;
                    uint16_t nbit = (uint16_t)(1 << nc);
                    if (!(hole_mask[nr] & nbit)) continue;
                    if (visited[nr] & nbit) continue;
                    visited[nr] |= nbit;
                    queue_r[back] = nr;
                    queue_c[back] = nc;
                    back++;
                }
            }

            remaining = hole_mask[r] & ~visited[r];
        }
    }

    return sections;
}

// Compute "hole ceiling weight": for each enclosed hole, count the number
// of filled cells above it in the same column, weighted by how high the
// hole is in the stack (higher holes = more urgent = higher weight).
//
// Scanning starts at `top_filled`: above it every cell is empty, so filled_above
// stays 0 and the `filled_above > 0` test can never fire.
static float compute_hole_ceiling_weight(const uint16_t* board, int board_height,
                                          int top_filled, const uint16_t* reachable) {
    float total_weight = 0.0f;

    for (int c = 0; c < BOARD_COLS; c++) {
        uint16_t bit = (1 << c);

        // Scan column top-to-bottom, track filled cells above
        int filled_above = 0;
        for (int r = top_filled; r < board_height; r++) {
            if (board[r] & bit) {
                filled_above++;
            } else {
                // Empty cell - check if it's an enclosed hole
                bool enclosed = !(reachable[r] & bit);
                if (enclosed && filled_above > 0) {
                    int hole_height = board_height - r;
                    float height_factor = (float)hole_height / (float)board_height;
                    total_weight += (float)filled_above * (1.0f + height_factor);
                }
            }
        }
    }

    return total_weight;
}

// ============================================================
// Spin Setup Detection
// ============================================================

// Check if a cell is filled (or out of bounds = filled)
static inline bool cell_filled(const uint16_t* board, int board_height, int r, int c) {
    if (r < 0 || r >= board_height || c < 0 || c >= BOARD_COLS) return true;
    return (board[r] & (1 << c)) != 0;
}

static inline bool cell_empty(const uint16_t* board, int board_height, int r, int c) {
    if (r < 0 || r >= board_height || c < 0 || c >= BOARD_COLS) return false;
    return (board[r] & (1 << c)) == 0;
}


// ============================================================
// Spin-Placement Counting
// ============================================================

// A pose whose cells all have empty sky above them can be reached by a straight drop.
static bool b2b_clear_sky(const uint16_t* board, int piece_type, int rot, int r, int c) {
    const PieceOrientation* ori = &B2B_PIECES[piece_type].orientations[rot];
    for (int i = 0; i < 4; i++) {
        if (ori->row_masks[i] == 0) continue;
        uint16_t cells = b2b_shift_row(ori->row_masks[i], c);
        for (int row = 0; row < r + i; row++) {
            if (board[row] & cells) return false;
        }
    }
    return true;
}

// An immobile pose is only reachable by a rotation.  Accept it when some resting pre-rotation
// pose fits, the kick sequence from there lands exactly here, and that pose has clear sky.
static bool b2b_kick_reachable(const uint16_t* board, int board_height,
                               int piece_type, int rot, int r, int c) {
    static const int deltas[3] = {1, 3, 2};
    for (int d = 0; d < 3; d++) {
        int delta = deltas[d];
        int from = (rot + 4 - delta) % 4;
        if (!b2b_check_collision(board, board_height, piece_type, from, r, c) &&
            b2b_check_collision(board, board_height, piece_type, from, r + 1, c) &&
            b2b_clear_sky(board, piece_type, from, r, c)) {
            return true;
        }
        int8_t (*table)[2] = (piece_type == PIECE_I) ? B2B_I_KICKS[from][rot] : B2B_KICKS[from][rot];
        int count = (delta == 2) ? 5 : 4;
        for (int k = 0; k < count; k++) {
            int kdr = table[k][0], kdc = table[k][1];
            if (kdr == 0 && kdc == 0 && count == 5) continue;
            int pr = r - kdr, pc = c - kdc;
            if (b2b_check_collision(board, board_height, piece_type, from, pr, pc)) continue;
            if (!b2b_check_collision(board, board_height, piece_type, rot, pr, pc)) continue;
            bool earlier_fits = false;
            for (int j = 0; j < k; j++) {
                int jr = table[j][0], jc = table[j][1];
                if (jr == 0 && jc == 0 && count == 5) continue;
                if (!b2b_check_collision(board, board_height, piece_type, rot, pr + jr, pc + jc)) {
                    earlier_fits = true; break;
                }
            }
            if (earlier_fits) continue;
            if (!b2b_check_collision(board, board_height, piece_type, from, pr + 1, pc)) continue;
            if (b2b_clear_sky(board, piece_type, from, pr, pc)) return true;
        }
    }
    return false;
}

typedef struct {
    float weighted_immobile_clearing;   // Queue-weighted sum of immobile + line-clearing placements
    float weighted_immobile_lines;      // Queue-weighted sum of clearable lines from immobile placements
    int best_pt, best_rot, best_r, best_c, best_lines;  // Best clearing placement (most lines, earliest piece)
} ImmobilePlacementResult;

// Spin-clear placements on this board for the upcoming pieces (hold first, then the queue):
// resting, immobile four ways (T: 3-corner rule), and reachable by a rotation.  Each piece's
// contribution is weighted 1/(queue position + 1) and capped by its count in the queue.
static ImmobilePlacementResult count_immobile_placements(
    const uint16_t* board, int board_height,
    const uint16_t* reachable,
    const int* upcoming_pieces,
    int num_upcoming,
    const int* piece_queue_count     // [8], count of each piece type in upcoming;
                                     // per-type reward is capped at this count so
                                     // four S-slots with one S in queue reward only
                                     // as much as one usable slot.
) {
    ImmobilePlacementResult res = {0.0f, 0.0f, PIECE_N, 0, 0, 0, 0};
    float best_w = 0.0f;

    if (num_upcoming <= 0) return res;

    uint16_t full_mask = (1 << BOARD_COLS) - 1;

    // Find highest filled row to bound the scan
    int top_filled = board_height;
    for (int r = 0; r < board_height; r++) {
        if (board[r] != 0) { top_filled = r; break; }
    }
    // Start a few rows above to catch pieces partially above the stack.  End a few rows
    // below: an immobile placement needs adjacent stack cells, so pieces well under the
    // stack top (outside rare hole cavities) cannot be immobile.
    int scan_start = top_filled - 3;
    if (scan_start < 0) scan_start = 0;
    int scan_end = top_filled + 5;
    if (scan_end > board_height) scan_end = board_height;
    int last_row = scan_end + 3 < board_height ? scan_end + 3 : board_height;
    bool clearable = false;
    for (int r = scan_start; r < last_row; r++) {
        if (__builtin_popcount(board[r] & full_mask) >= 6) {
            clearable = true;
            break;
        }
    }
    if (!clearable) return res;

    // Build per-piece-type best weight from queue position.
    // If a piece appears multiple times in the queue, use the best (earliest)
    // weight. Weight for position i = 1.0 / (i + 1).
    float piece_weight[8]; // indexed by piece type (0=N unused, 1-7)
    memset(piece_weight, 0, sizeof(piece_weight));
    for (int i = 0; i < num_upcoming; i++) {
        int pt = upcoming_pieces[i];
        if (pt < PIECE_I || pt > PIECE_Z) continue;
        float w = 1.0f / (float)(i + 1);
        if (w > piece_weight[pt]) {
            piece_weight[pt] = w;
        }
    }

    // Iterate over piece types that have non-zero weight
    for (int pt = PIECE_I; pt <= PIECE_Z; pt++) {
        if (piece_weight[pt] <= 0.0f) continue;
        if (pt == PIECE_O) continue;

        float w = piece_weight[pt];

        // Per-piece accumulators: count all valid clearing placements/lines for
        // this piece type, then apply the queue-count cap at the end.
        int clearing_placements_this_piece = 0;
        int lines_this_piece = 0;

        for (int rot = 0; rot < ROTATIONS; rot++) {
            PieceOrientation* ori = &B2B_PIECES[pt].orientations[rot];

            for (int r = scan_start; r < scan_end; r++) {
                if (r + ori->min_row < 0) continue;
                if (r + ori->max_row >= board_height) break;

                for (int c = -ori->min_col; c < BOARD_COLS - ori->max_col; c++) {
                    // The footprint fits and completes at least one row.
                    bool fits = true;
                    int lines = 0;
                    for (int i = 0; i < 4; i++) {
                        if (ori->row_masks[i] == 0) continue;
                        int br = r + i;
                        uint16_t shifted = b2b_shift_row(ori->row_masks[i], c);
                        if (board[br] & shifted) { fits = false; break; }
                        if (((board[br] | shifted) & full_mask) == full_mask) lines++;
                    }
                    if (!fits || !lines) continue;

                    // 2. REACHABLE: at least one piece cell is reachable
                    bool any_reachable = false;
                    for (int i = 0; i < 4 && !any_reachable; i++) {
                        if (ori->row_masks[i] == 0) continue;
                        int br = r + i;
                        uint16_t shifted = b2b_shift_row(ori->row_masks[i], c);
                        if (reachable[br] & shifted) any_reachable = true;
                    }
                    if (!any_reachable) continue;

                    // 3. SPIN: resting, and immobile (ALL_MINI) or a T-spin by the corner
                    //    rule; either way the piece must arrive by a rotation.
                    if (!b2b_check_collision(board, board_height, pt, rot, r + 1, c)) continue;
                    if (pt == PIECE_T) {
                        if (detect_t_spin(board, board_height, r, c, rot, 0) == SPIN_NONE) continue;
                    } else {
                        if (!b2b_check_collision(board, board_height, pt, rot, r - 1, c)) continue;
                        if (!b2b_check_collision(board, board_height, pt, rot, r, c + 1)) continue;
                        if (!b2b_check_collision(board, board_height, pt, rot, r, c - 1)) continue;
                    }
                    if (!b2b_kick_reachable(board, board_height, pt, rot, r, c)) continue;

                    clearing_placements_this_piece++;
                    lines_this_piece += lines;
                    if (lines > res.best_lines || (lines == res.best_lines && w > best_w)) {
                        res.best_pt = pt; res.best_rot = rot; res.best_r = r; res.best_c = c;
                        res.best_lines = lines; best_w = w;
                    }
                }
            }
        }

        // Apply queue-count cap: a piece appearing once in the queue can only use ONE
        // spin slot on the next drop.  For non-T immobile placements clears are almost
        // always singles (ALL_MINI logic), so queue_count * 4 is a safe line ceiling.
        int qc = 0;
        if (piece_queue_count != NULL && pt >= 0 && pt < 8) qc = piece_queue_count[pt];
        if (qc <= 0) qc = 1; // defensive: weight was non-zero, so piece IS in queue

        int capped_clearing   = clearing_placements_this_piece < qc ? clearing_placements_this_piece : qc;
        int lines_cap         = qc * 4;
        int capped_lines      = lines_this_piece < lines_cap ? lines_this_piece : lines_cap;

        res.weighted_immobile_clearing += w * (float)capped_clearing;
        res.weighted_immobile_lines    += w * (float)capped_lines;
    }

    return res;
}


// Per-column heights + the board-shape stats the eval actually reads.
typedef struct {
    int col_heights[BOARD_COLS];
    int max_height;
    float avg_height;
    int holes;
    float hole_ceiling_weight;           // Weighted count of filled cells above enclosed holes
    float immobile_clearing_placements;  // Queue-weighted immobile + line-clearing placements
    float immobile_clearable_lines;      // Queue-weighted clearable lines from immobile placements
    float bumpiness_exempted;            // Bumpiness excluding adjacencies around the deepest well
    int chain_len;                       // Consecutive spin clears affordable with the upcoming pieces, greedy, max 4
} BoardStats;


static BoardStats compute_board_stats(const uint16_t* board, int board_height,
                                      const int* upcoming_pieces, int num_upcoming,
                                      const int8_t* height_hint) {
    BoardStats s;
    memset(&s, 0, sizeof(s));

    // Column heights - cached hint when available, else scan.
    if (height_hint) {
        for (int c = 0; c < BOARD_COLS; c++) s.col_heights[c] = height_hint[c];
    } else {
        for (int c = 0; c < BOARD_COLS; c++) {
            s.col_heights[c] = 0;
            uint16_t bit = (1 << c);
            for (int r = 0; r < board_height; r++) {
                if (board[r] & bit) { s.col_heights[c] = board_height - r; break; }
            }
        }
    }

    // Max + average height.
    float total_h = 0;
    for (int c = 0; c < BOARD_COLS; c++) {
        if (s.col_heights[c] > s.max_height) s.max_height = s.col_heights[c];
        total_h += s.col_heights[c];
    }
    s.avg_height = total_h / BOARD_COLS;

    // Raw bumpiness (local; the eval reads only the well-exempted variant below).
    float bumpiness = 0.0f;
    for (int c = 0; c < BOARD_COLS - 1; c++) {
        bumpiness += fabsf((float)(s.col_heights[c] - s.col_heights[c + 1]));
    }

    // First non-empty row; bounds every per-leaf scan below (the stack is ~2-5
    // rows of a 40-row board, so the rest is air).
    int top_filled = board_height;
    for (int r = 0; r < board_height; r++) {
        if (board[r] != 0) { top_filled = r; break; }
    }

    // Flood-fill reachability (feeds the hole + immobile scans).
    uint16_t reachable[BOARD_ROWS];
    compute_reachability(board, board_height, top_filled, reachable);

    // Immobile (b2b-maintaining) spin placements + T-piece queue count.
    int piece_queue_count[8] = {0};
    for (int i = 0; i < num_upcoming; i++) {
        int pt = upcoming_pieces[i];
        if (pt >= 0 && pt < 8) piece_queue_count[pt]++;
    }
    ImmobilePlacementResult ipr = count_immobile_placements(board, board_height, reachable,
                                                            upcoming_pieces, num_upcoming,
                                                            piece_queue_count);
    s.immobile_clearing_placements = ipr.weighted_immobile_clearing;
    s.immobile_clearable_lines = ipr.weighted_immobile_lines;

    // Hole metrics.
    s.holes = count_hole_sections(board, board_height, reachable);
    if (W_HOLE_CEILING != 0.0f) {
        s.hole_ceiling_weight = compute_hole_ceiling_weight(board, board_height,
                                                           top_filled, reachable);
    }

    // Greedy ordered chain: at each step the carried piece or the next queue piece makes a
    // spin clear on the scratch board; the other is carried forward.
    // W_CHAIN pays nothing below length 2, and a walk from a single piece cannot reach it, so
    // the deepest ply (queue spent, hold only) is skipped rather than scanned for a zero.
    if (num_upcoming >= 2) {
        uint16_t sb[BOARD_ROWS];
        memcpy(sb, board, sizeof(uint16_t) * board_height);
        uint16_t sreach[BOARD_ROWS];
        memcpy(sreach, reachable, sizeof(uint16_t) * board_height);
        int stop_r = top_filled;
        int carry = upcoming_pieces[0], idx = 1, len = 0;
        while (len < 4) {
            int pair[2] = {carry, idx < num_upcoming ? upcoming_pieces[idx] : PIECE_N};
            int np = pair[1] == PIECE_N ? 1 : 2;
            int pq[8] = {0};
            for (int k = 0; k < np; k++) pq[pair[k]]++;
            ImmobilePlacementResult ir = count_immobile_placements(sb, board_height, sreach, pair, np, pq);
            if (ir.best_pt == PIECE_N) break;
            lock_piece_on_board(sb, board_height, ir.best_pt, ir.best_rot, ir.best_r, ir.best_c);
            clear_lines(sb, board_height);
            len++;
            if (ir.best_pt == carry) carry = pair[1];
            idx++;
            if (carry == PIECE_N) break;
            stop_r = board_height;
            for (int r = 0; r < board_height; r++) if (sb[r] != 0) { stop_r = r; break; }
            compute_reachability(sb, board_height, stop_r, sreach);
        }
        s.chain_len = len;
    }

    // Deepest well column - the only well stat the eval needs (bumpiness exemption).
    int well_col = -1, well_depth = 0;
    for (int c = 0; c < BOARD_COLS; c++) {
        int left_h = (c > 0) ? s.col_heights[c - 1] : board_height;
        int right_h = (c < BOARD_COLS - 1) ? s.col_heights[c + 1] : board_height;
        int min_neighbor = (left_h < right_h) ? left_h : right_h;
        int depth = min_neighbor - s.col_heights[c];
        if (depth >= 2 && depth > well_depth) { well_depth = depth; well_col = c; }
    }

    // Bumpiness, exempting the two adjacencies around the deepest well.
    s.bumpiness_exempted = bumpiness;
    if (well_col >= 0) {
        if (well_col > 0)
            s.bumpiness_exempted -= fabsf((float)(s.col_heights[well_col - 1] - s.col_heights[well_col]));
        if (well_col < BOARD_COLS - 1)
            s.bumpiness_exempted -= fabsf((float)(s.col_heights[well_col] - s.col_heights[well_col + 1]));
        if (s.bumpiness_exempted < 0.0f) s.bumpiness_exempted = 0.0f;
    }

    return s;
}

// ── Deterministic beam finalize ──────────────────────────────
// The OpenMP beam expansion appends children in nondeterministic (thread-timing)
// order.  Selection is therefore a strict TOTAL order - higher score first, ties
// broken by the cached state hash then the depth-0 origin - so which states
// survive (and which depth-0 move is ultimately credited) is independent of how
// the threads interleaved.  Identical states share a hash AND a score, so they
// sort adjacent and are deduped, keeping the canonical (lowest depth-0) ancestor.
static int beam_cmp(const void* pa, const void* pb) {
    const SearchState* a = (const SearchState*)pa;
    const SearchState* b = (const SearchState*)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    if (a->sort_hash < b->sort_hash) return -1;
    if (a->sort_hash > b->sort_hash) return 1;
    if (a->depth0_placement_idx < b->depth0_placement_idx) return -1;
    if (a->depth0_placement_idx > b->depth0_placement_idx) return 1;
    return 0;
}

// Sort the freshly-expanded beam by the total order, drop duplicate states
// (same-hash entries are adjacent because a state's score is deterministic),
// and keep at most K.  Fully deterministic regardless of append order.



#define BEAM_STRATA 8
static inline int beam_stratum(const SearchState* s) {
    return s->rows_cleared < BEAM_STRATA - 1 ? s->rows_cleared : BEAM_STRATA - 1;
}

static int finalize_beam(SearchState* beam, int n, int K) {
    if (n <= 0) return 0;
    qsort(beam, n, sizeof(SearchState), beam_cmp);
    int w = 1;
    for (int i = 1; i < n; i++) {
        if (beam[i].sort_hash == beam[w - 1].sort_hash) continue;  // dup of a kept entry
        beam[w++] = beam[i];
    }
    int kept = w;
    if (w > K) {
        // Per-stratum quota so no-clear lines survive next to lines that cleared early.
        int count[BEAM_STRATA] = {0}, taken[BEAM_STRATA] = {0};
        for (int i = 0; i < w; i++) count[beam_stratum(&beam[i])]++;
        int nonempty = 0;
        for (int b = 0; b < BEAM_STRATA; b++) if (count[b]) nonempty++;
        int quota = K / nonempty;
        uint8_t* keep = (uint8_t*)calloc((size_t)w, 1);
        kept = 0;
        for (int i = 0; i < w; i++) {
            int b = beam_stratum(&beam[i]);
            if (taken[b] < quota) { taken[b]++; keep[i] = 1; kept++; }
        }
        for (int i = 0; i < w && kept < K; i++) {
            if (!keep[i]) { keep[i] = 1; kept++; }
        }
        int o = 0;
        for (int i = 0; i < w; i++) if (keep[i]) beam[o++] = beam[i];
        free(keep);
    }
    return kept;
}

#define ROOT_UNEXPLORED_SCORE (-1e20f)

static void record_root_frontier(float* scores, int roots,
                                 const SearchState* frontier, int count) {
    for (int i = 0; i < roots; i++) scores[i] = ROOT_UNEXPLORED_SCORE;
    for (int i = 0; i < count; i++) {
        int root = frontier[i].depth0_placement_idx;
        if (root >= 0 && root < roots && frontier[i].score > scores[root])
            scores[root] = frontier[i].score;
    }
}

int b2b_root_score_version(void) { return 3; }

static float evaluate_state(const SearchState* state, int board_height,
                            const int* queue, int queue_len) {
    uint64_t _tt_h = tt_hash(state, board_height);
    uint32_t _tt_idx = (uint32_t)(_tt_h & TT_MASK);
    TTEntry* _tt_e = &g_tt[_tt_idx];
    if (_tt_e->hash == _tt_h && _tt_e->generation != 0 &&
        (g_tt_generation - _tt_e->generation) <= TT_GENERATION_EXPIRY) {
        return _tt_e->score;
    }

    float score = 0.0f;

    int upcoming[MAX_SEARCH_DEPTH + 2];
    int num_upcoming = 0;
    if (state->hold_piece != PIECE_N) {
        upcoming[num_upcoming++] = state->hold_piece;
    }
    for (int i = state->next_queue_idx; i < queue_len && num_upcoming < MAX_SEARCH_DEPTH + 2; i++) {
        upcoming[num_upcoming++] = queue[i];
    }

    BoardStats bs = compute_board_stats(state->board, board_height,
                                        upcoming, num_upcoming, state->col_heights);

    int effective_h = bs.max_height + state->garbage_remaining;

    // Instant death - inviolable floor: spawn box blocked, or a column at the height cap.
    if (spawn_envelope_blocked_c(state->board) || effective_h >= DEATH_HEIGHT_CAP) {
        return -1e6f;
    }

    float h_ratio = (float)effective_h / (float)HEIGHT_REF;

    // ── Survival wall ─────────────────────────────────────────
    // Near-death cliff: within NEAR_DEATH_ZONE rows of the death line, a penalty
    // that beats every positive term combined (slack=0 => the next block kills us).
    if (effective_h >= HEIGHT_REF - NEAR_DEATH_ZONE) {
        int slack = HEIGHT_REF - 1 - effective_h;
        score -= W_NEAR_DEATH * (float)(NEAR_DEATH_ZONE - slack);
    }
    // Smooth height (quartic) + linear volume penalty (rewards board emptiness).
    // The volume penalty reads the parent skyline on an unlicensed D_cash lock.
    score -= W_HEIGHT_QUARTIC * h_ratio * h_ratio * h_ratio * h_ratio;
    {
        float avg_h = state->unlicensed_cash ? state->parent_avg_height : bs.avg_height;
        score -= W_AVG_HEIGHT * avg_h;
    }
    // Bumpiness (well-column-exempted so deliberate spin/Tetris wells aren't double-penalized).
    score -= W_BUMPINESS * bs.bumpiness_exempted;

    // ── Hole accounting ───────────────────────────────────────
    float hole_mult = 1.0f + 0.5f * h_ratio;
    if (bs.holes > 0) {
        score -= W_HOLES * (float)bs.holes * hole_mult;
    }
    if (bs.hole_ceiling_weight > 0.0f) {
        score -= W_HOLE_CEILING * bs.hole_ceiling_weight;  // burying holes deeper is worse
    }

    // ── B2B economy (store terms; W_B2B_LINEAR is the hoarding driver) ─────────
    // W_B2B_FLAT fires for b2b >= 0, so it ALSO rewards starting b2b (b2b==0).
    if (state->b2b >= 0) {
        score += W_B2B_FLAT;
    }
    if (state->b2b > 0) {
        score += W_B2B_SQRT * sqrtf((float)state->b2b);
        score += W_B2B_LINEAR * (float)state->b2b;
    }

    // ── Attack realization ────────────────────────────────────
    // Realized attack along the path + banked b2b (pending surge ~= b2b on break).
    // Unlicensed D_cash (leftover I/PC at combo<0) does not enter APP/attack.
    float atk_real = state->total_attack - state->unlicensed_cash_A;
    if (atk_real < 0.0f) atk_real = 0.0f;
    float atk_credit = atk_real + (state->b2b > 0 ? (float)state->b2b : 0.0f);
    if (atk_credit > 0.0f) {
        score += W_ATTACK_TOTAL * atk_credit;
    }
    // Direct APP (attack-per-piece), counting stored b2b as pending surge attack.
    if (state->pieces_placed > 0) {
        float b2b_val = state->b2b > 0 ? (float)state->b2b : 0.0f;
        score += W_APP * ((atk_real + b2b_val) / (float)state->pieces_placed);
    }
    // Garbage prevention: keeping imminent garbage off the board (cancel or block-push).
    if (state->garbage_prevented > 0.0f) {
        score += W_GARBAGE_PREVENT * state->garbage_prevented;
    }

    // ── Spin-setup structure (b2b-maintaining clear potential) ─────────────────
    // b2b-maintaining (immobile/spin) clear slots ready on this board.
    if (bs.immobile_clearing_placements > 0.0f) {
        float line_reward = W_IMMOBILE_CLEAR * sqrtf(bs.immobile_clearing_placements);
        line_reward += W_IMMOBILE_LINES * bs.immobile_clearable_lines;  // uncapped
        score += line_reward;
    }
    score += W_CHAIN[bs.chain_len];
    score += W_EXEC_RAMP * (float)state->chain_ramp;

    _tt_e->hash = _tt_h;
    _tt_e->score = score;
    _tt_e->generation = g_tt_generation;
    return score;
}

// ============================================================
// Key Sequence Reconstruction (for depth-0 move output)
// ============================================================

static void b2b_write_sequence(const BFSStateMeta* meta, int bfs_state,
                               int is_hold, int max_len, int64_t* out_row) {
    int len = 0;
    int path[BFS_STATE_SPACE];
    int curr = bfs_state;

    while (meta[curr].parent != -1) {
        path[len++] = meta[curr].last_move;
        curr = meta[curr].parent;
    }

    int p = 0;
    out_row[p++] = KEY_START;
    if (is_hold) out_row[p++] = KEY_HOLD;

    // Only a terminal soft drop may exceed the movement budget.
    int max_path_keys = max_len - p - 1;
    int start = len > max_path_keys;
    for (int i = len - 1; i >= start; i--) {
        out_row[p++] = path[i];
    }

    out_row[p++] = KEY_HARD_DROP; // Always fits now
    while (p < max_len) out_row[p++] = KEY_PAD;
}

static int beam_find_placements(const uint16_t* board, int height, int piece,
                                Placement* out, BeamRootPaths* root,
                                int max_len, bool hold, bool exact_locks) {
    if (!exact_locks)
        return find_placements(board, height, piece, out, MAX_PLACEMENTS,
                               max_len - 2 - hold, root ? root->legacy : NULL);

    static __thread LockPath paths[BFS_STATE_SPACE * 4];
    int count = enumerate_bounded_lock_paths_c(board, height, piece, SPAWN_ROW, 3,
                                               hold, false, max_len - 1,
                                               BFS_STATE_SPACE * 4, paths);
    if (count < 0) return 0;
    if (count > MAX_PLACEMENTS) count = MAX_PLACEMENTS;
    for (int i = 0; i < count; i++) {
        const LockPath* path = &paths[i];
        int origin = B2B_PIECES[piece].orientations[path->rotation].min_col;
        out[i] = (Placement){.rot = path->rotation, .col = path->norm_col - origin,
                             .landing_row = path->landing_row, .spin_type = path->spin,
                             .bfs_state = i};
    }
    if (root) memcpy(root->exact, paths, (size_t)count * sizeof(LockPath));
    return count;
}

static void beam_write_sequence(const BeamRootPaths* root, int index, int hold,
                                int max_len, bool exact_locks, int64_t* out) {
    if (!exact_locks) {
        b2b_write_sequence(root->legacy, index, hold, max_len, out);
        return;
    }
    const LockPath* path = &root->exact[index];
    out[0] = KEY_START;
    for (int i = 0; i < path->length; i++) out[i + 1] = path->keys[i];
    for (int i = path->length + 1; i < max_len; i++) out[i] = KEY_PAD;
}

static bool beam_within_limits(const SearchState* state, int height, int previous_bank,
                                const BeamOptions* options) {
    if (options->keep_bank && state->b2b < previous_bank) return false;
    if (options->max_holes < 0) return true;
    int top = height - max_stack_height_c(state->board, height);
    return count_board_enclosed_cells(state->board, height, top) <= options->max_holes;
}

// ============================================================
// Parallel beam child expansion helper (depths 1+)
// ============================================================

// Thread-safe child expansion: builds a child state from a parent + placement,
// evaluates it, and atomically inserts into next_beam if it passes all filters.
static inline void expand_and_insert(
    SearchState* next_beam, int* next_beam_size_ptr, int max_next,
    const SearchState* parent,
    int board_height,
    int piece_type, const Placement* pl,
    int new_hold_piece,
    int new_queue_idx,
    uint8_t new_bag_seen,
    const int* queue, int queue_len,
    const BeamOptions* options
) {
    SearchState child;
    memcpy(child.board, parent->board, sizeof(uint16_t) * board_height);
    lock_piece_on_board(child.board, board_height, piece_type, pl->rot, pl->landing_row, pl->col);
    int clears = clear_lines(child.board, board_height);

    bool perfect_clear = true;
    for (int r = 0; r < board_height; r++) {
        if (child.board[r] != 0) { perfect_clear = false; break; }
    }

    AttackResult ar = compute_attack(clears, pl->spin_type, parent->b2b, parent->combo, perfect_clear);

    child.b2b = ar.new_b2b;
    child.combo = ar.new_combo;
    child.total_attack = parent->total_attack + ar.attack;
    child.pieces_placed = parent->pieces_placed + 1;
    child.rows_cleared = parent->rows_cleared + clears;
    child.chain_ramp = parent->chain_ramp + ((clears > 0 && ar.b2b_maintaining && parent->combo >= 0) ? parent->combo + 1 : 0);
    child.hold_piece = new_hold_piece;
    child.next_queue_idx = new_queue_idx;
    child.depth0_placement_idx = parent->depth0_placement_idx;
    child.bag_seen = new_bag_seen;

    bool pushed_garbage = false;
    int prevented = 0;
    {
        int gr = parent->garbage_remaining;
        int gt = parent->garbage_timer;
        int gr_initial = gr;
        bool was_imminent = (gt <= 0 && gr_initial > 0);
        int cancelled = 0;
        if (ar.attack > 0 && gr > 0) {
            cancelled = ((int)ar.attack > gr) ? gr : (int)ar.attack;
            gr -= cancelled;
        }
        if (clears == 0 && gr > 0) {
            if (gt <= 0) {
                push_simulated_garbage(child.board, board_height, gr);
                gr = 0;
                pushed_garbage = true;
            } else {
                gt--;
            }
        }
        // Only count prevention when garbage was about to push.  If we pushed,
        // only the cancelled portion was kept off the board; otherwise a clear
        // (or full cancel) blocked the entire imminent push.
        if (was_imminent) {
            prevented = pushed_garbage ? cancelled : gr_initial;
        }
        child.garbage_remaining = gr;
        child.garbage_timer = gt;
    }
    child.garbage_prevented = parent->garbage_prevented + (float)prevented;

    if (clears == 0 && !pushed_garbage) {
        patch_col_heights_after_place(parent->col_heights, piece_type, pl->rot,
                                      pl->landing_row, pl->col, board_height,
                                      child.col_heights);
    } else {
        compute_col_heights_full(child.board, board_height, child.col_heights);
    }

    if (placement_is_dead(&child, board_height) ||
        !beam_within_limits(&child, board_height, parent->b2b, options)) return;

    latch_unlicensed_cash(&child, clears, pl->spin_type, perfect_clear, parent->combo,
                          mean_col_heights(parent->col_heights), ar.attack);

    // Full eval for every surviving child.
    child.score = evaluate_state(&child, board_height, queue, queue_len);
    child.sort_hash = state_hash(&child, board_height);  // cached tiebreak key for finalize_beam

    int slot = __atomic_fetch_add(next_beam_size_ptr, 1, __ATOMIC_RELAXED);
    if (slot < max_next) {
        next_beam[slot] = child;
    }
}

// ============================================================
// Beam Search Entry Point
// ============================================================

static void b2b_search_impl(
    BeamOptions options,
    const uint16_t* board_rows,     // Board bitmasks (board_height rows)
    int board_height,               // Typically 24
    int active_piece,               // Current active piece type (1-7)
    int hold_piece,                 // Current hold piece type (0=N/empty, 1-7)
    const int* queue,               // Piece types in queue
    int queue_len,                  // Number of pieces in queue
    int b2b,                        // Current b2b counter (-1 = none)
    int combo,                      // Current combo counter (-1 = none)
    int total_garbage,              // Total garbage lines in queue
    int garbage_push_delay,         // Ticks until garbage pushes (0 = immediate)
    int bag_seen_init,              // Bitmask: pieces consumed from current bag (after queue)
    int search_depth,               // Max search depth
    int beam_width,                 // Beam width
    int max_len,                    // Max key sequence length
    int* out_action_index,          // Output: action index
    int64_t* out_best_sequence,     // Output: key sequence (length max_len)
    // --- Optional per-root candidate output (for policy/value distillation) ---
    // Legal roots are emitted up to max_roots. Scores are last-frontier maxima;
    // roots absent from that frontier receive ROOT_UNEXPLORED_SCORE.
    // A nonempty, untruncated export has the chosen final-depth state's maximum.
    int max_roots,
    int* out_num_roots,
    int* out_root_action_indices,   // [max_roots]
    float* out_root_scores,         // [max_roots]
    int64_t* out_root_sequences,    // [max_roots * max_len]
    int* out_root_landing_rows      // [max_roots] BFS lock row (0..board_height-1)
) {
    if (out_num_roots) *out_num_roots = 0;
    bool exact_locks = options.exact_locks;
    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    tt_new_generation();
    set_queue_digest(queue, queue_len);

    // Clamp parameters
    if (search_depth > MAX_SEARCH_DEPTH) search_depth = MAX_SEARCH_DEPTH;
    if (beam_width > MAX_BEAM_WIDTH) beam_width = MAX_BEAM_WIDTH;
    if (search_depth < 1) search_depth = 1;

    uint8_t initial_bag_seen = (uint8_t)(bag_seen_init & 0xFF);

    // Allocate beam arrays (current and next)
    // Use heap allocation since these can be large
    // Extra capacity when speculative depths are active (multiple pieces per beam state)
    int spec_mult = (search_depth > queue_len + 1) ? 2 : 1;
    int max_next = beam_width * MAX_PLACEMENTS * spec_mult;
    if (max_next > MAX_BEAM_WIDTH * MAX_PLACEMENTS * 2) max_next = MAX_BEAM_WIDTH * MAX_PLACEMENTS * 2;
    SearchState* curr_beam = (SearchState*)malloc(max_next * sizeof(SearchState));
    SearchState* next_beam = (SearchState*)malloc(max_next * sizeof(SearchState));
    int curr_beam_size = 0;
    int next_beam_size = 0;

    if (!curr_beam || !next_beam) {
        // Allocation failed
        *out_action_index = -1;
        for (int i = 0; i < max_len; i++) out_best_sequence[i] = KEY_PAD;
        free(curr_beam);
        free(next_beam);
        return;
    }

    // Store depth-0 BFS meta and placement info for sequence reconstruction
    static __thread BeamRootPaths depth0_paths[2];
    static __thread Placement depth0_placements[MAX_PLACEMENTS * 2];
    static __thread int depth0_is_hold[MAX_PLACEMENTS * 2];
    int depth0_count = 0;

    // Root labels share the final search frontier's horizon.
    const bool want_roots = (out_num_roots != NULL && max_roots > 0);
    static __thread float root_best[MAX_PLACEMENTS * 2];

    // Treat any pending garbage as imminent at depth 0 (timer = 0).  In the
    // env, the front-of-queue garbage has already ticked once between the last
    // move and this one, so by the time the search runs it's effectively about
    // to push.  Modeling it as imminent both matches the env state and lets
    // the depth-0 garbage_prevented reward fire on the move actually executed.
    (void)garbage_push_delay;
    int init_garbage_timer = 0;

    // Precompute the root board's column heights once so every depth-0
    // placement can incrementally patch from it.
    int8_t root_col_heights[BOARD_COLS];
    compute_col_heights_full(board_rows, board_height, root_col_heights);

    // ---- Depth 0: enumerate placements for active piece and hold piece ----

    // Fallback: save the first placement found at depth 0 (even if dead)
    // so we always have a move to return if the beam goes empty.
    Placement fallback_pl = {0};
    int fallback_is_hold = 0;
    int fallback_piece = active_piece;
    bool have_fallback = false;

    Placement placements[MAX_PLACEMENTS];
    int np;

    // Active piece placements
    np = beam_find_placements(board_rows, board_height, active_piece, placements,
                              &depth0_paths[0], max_len, false, exact_locks);
    if (np > 0 && !have_fallback) {
        fallback_pl = placements[0]; fallback_is_hold = 0;
        fallback_piece = active_piece;
        have_fallback = true;
    }

    for (int i = 0; i < np && depth0_count < MAX_PLACEMENTS * 2; i++) {
        Placement* pl = &placements[i];
        SearchState* s = &next_beam[next_beam_size];

        memcpy(s->board, board_rows, sizeof(uint16_t) * board_height);
        lock_piece_on_board(s->board, board_height, active_piece, pl->rot, pl->landing_row, pl->col);
        int clears = clear_lines(s->board, board_height);

        bool perfect_clear = true;
        for (int r = 0; r < board_height; r++) {
            if (s->board[r] != 0) { perfect_clear = false; break; }
        }

        AttackResult ar = compute_attack(clears, pl->spin_type, b2b, combo, perfect_clear);

        s->b2b = ar.new_b2b;
        s->combo = ar.new_combo;
        s->total_attack = ar.attack;
        s->pieces_placed = 1;
        s->rows_cleared = clears;
        s->chain_ramp = (clears > 0 && ar.b2b_maintaining && combo >= 0) ? combo + 1 : 0;
        s->hold_piece = hold_piece;
        s->next_queue_idx = 0;
        s->depth0_placement_idx = depth0_count;
        s->bag_seen = initial_bag_seen;

        bool pushed_garbage = false;
        {
            int gr = total_garbage;
            int gt = init_garbage_timer;
            int gr_initial = gr;
            bool was_imminent = (gt <= 0 && gr_initial > 0);
            int gc = 0;
            int prevented = 0;
            if (ar.attack > 0 && gr > 0) {
                gc = ((int)ar.attack > gr) ? gr : (int)ar.attack;
                gr -= gc;
            }
            if (clears == 0 && gr > 0) {
                if (gt <= 0) {
                    push_simulated_garbage(s->board, board_height, gr);
                    gr = 0;
                    pushed_garbage = true;
                } else {
                    gt--;
                }
            }
            if (was_imminent) {
                prevented = pushed_garbage ? gc : gr_initial;
            }
            s->garbage_remaining = gr;
            s->garbage_timer = gt;
            s->garbage_prevented = (float)prevented;
        }

        if (clears == 0 && !pushed_garbage) {
            patch_col_heights_after_place(root_col_heights, active_piece, pl->rot,
                                          pl->landing_row, pl->col, board_height,
                                          s->col_heights);
        } else {
            compute_col_heights_full(s->board, board_height, s->col_heights);
        }

        latch_unlicensed_cash(s, clears, pl->spin_type, perfect_clear, combo,
                              mean_col_heights(root_col_heights), ar.attack);
                s->score = evaluate_state(s, board_height, queue, queue_len);
                s->sort_hash = state_hash(s, board_height);

        depth0_placements[depth0_count] = *pl;
        depth0_is_hold[depth0_count] = 0;
        depth0_count++;
        // Near-death roots are emitted as (very-low-scored) candidates but NOT expanded:
        // skipping next_beam_size++ reuses this slot for the next root.
        if (placement_is_dead(s, board_height) ||
            !beam_within_limits(s, board_height, b2b, &options)) continue;
        next_beam_size++;
    }

    // Hold piece placements
    if (hold_piece != PIECE_N) {
        // Swap: play hold piece, hold becomes active
        np = beam_find_placements(board_rows, board_height, hold_piece, placements,
                                  &depth0_paths[1], max_len, true, exact_locks);
        if (np > 0 && !have_fallback) {
            fallback_pl = placements[0]; fallback_is_hold = 1;
            fallback_piece = hold_piece;
            have_fallback = true;
        }

        for (int i = 0; i < np && depth0_count < MAX_PLACEMENTS * 2; i++) {
            Placement* pl = &placements[i];
            SearchState* s = &next_beam[next_beam_size];

            memcpy(s->board, board_rows, sizeof(uint16_t) * board_height);
            lock_piece_on_board(s->board, board_height, hold_piece, pl->rot, pl->landing_row, pl->col);
            int clears = clear_lines(s->board, board_height);

            bool perfect_clear = true;
            for (int r = 0; r < board_height; r++) {
                if (s->board[r] != 0) { perfect_clear = false; break; }
            }

            AttackResult ar = compute_attack(clears, pl->spin_type, b2b, combo, perfect_clear);

            s->b2b = ar.new_b2b;
            s->combo = ar.new_combo;
            s->total_attack = ar.attack;
            s->pieces_placed = 1;
            s->rows_cleared = clears;
            s->chain_ramp = (clears > 0 && ar.b2b_maintaining && combo >= 0) ? combo + 1 : 0;
            s->hold_piece = active_piece;
            s->next_queue_idx = 0;
            s->depth0_placement_idx = depth0_count;
            s->bag_seen = initial_bag_seen;

            bool pushed_garbage = false;
            {
                int gr = total_garbage;
                int gt = init_garbage_timer;
                int gr_initial = gr;
                bool was_imminent = (gt <= 0 && gr_initial > 0);
                int gc = 0;
                int prevented = 0;
                if (ar.attack > 0 && gr > 0) {
                    gc = ((int)ar.attack > gr) ? gr : (int)ar.attack;
                    gr -= gc;
                }
                if (clears == 0 && gr > 0) {
                    if (gt <= 0) {
                        push_simulated_garbage(s->board, board_height, gr);
                        gr = 0;
                        pushed_garbage = true;
                    } else {
                        gt--;
                    }
                }
                if (was_imminent) {
                    prevented = pushed_garbage ? gc : gr_initial;
                }
                s->garbage_remaining = gr;
                s->garbage_timer = gt;
                s->garbage_prevented = (float)prevented;
            }

            if (clears == 0 && !pushed_garbage) {
                patch_col_heights_after_place(root_col_heights, hold_piece, pl->rot,
                                              pl->landing_row, pl->col, board_height,
                                              s->col_heights);
            } else {
                compute_col_heights_full(s->board, board_height, s->col_heights);
            }

            latch_unlicensed_cash(s, clears, pl->spin_type, perfect_clear, combo,
                                  mean_col_heights(root_col_heights), ar.attack);
                s->score = evaluate_state(s, board_height, queue, queue_len);
                s->sort_hash = state_hash(s, board_height);

            depth0_placements[depth0_count] = *pl;
            depth0_is_hold[depth0_count] = 1;
            depth0_count++;
            // Emit near-death roots as candidates but don't expand (see no-hold branch).
            if (placement_is_dead(s, board_height) ||
                !beam_within_limits(s, board_height, b2b, &options)) continue;
            next_beam_size++;
        }
    } else if (queue_len > 0) {
        // No hold piece yet - hold swaps active with first queue piece
        int swap_piece = queue[0];
        np = beam_find_placements(board_rows, board_height, swap_piece, placements,
                                  &depth0_paths[1], max_len, true, exact_locks);
        if (np > 0 && !have_fallback) {
            fallback_pl = placements[0]; fallback_is_hold = 1;
            fallback_piece = swap_piece;
            have_fallback = true;
        }

        for (int i = 0; i < np && depth0_count < MAX_PLACEMENTS * 2; i++) {
            Placement* pl = &placements[i];
            SearchState* s = &next_beam[next_beam_size];

            memcpy(s->board, board_rows, sizeof(uint16_t) * board_height);
            lock_piece_on_board(s->board, board_height, swap_piece, pl->rot, pl->landing_row, pl->col);
            int clears = clear_lines(s->board, board_height);

            bool perfect_clear = true;
            for (int r = 0; r < board_height; r++) {
                if (s->board[r] != 0) { perfect_clear = false; break; }
            }

            AttackResult ar = compute_attack(clears, pl->spin_type, b2b, combo, perfect_clear);

            s->b2b = ar.new_b2b;
            s->combo = ar.new_combo;
            s->total_attack = ar.attack;
            s->pieces_placed = 1;
            s->rows_cleared = clears;
            s->chain_ramp = (clears > 0 && ar.b2b_maintaining && combo >= 0) ? combo + 1 : 0;
            s->hold_piece = active_piece;
            s->next_queue_idx = 1;
            s->depth0_placement_idx = depth0_count;
            s->bag_seen = initial_bag_seen;

            bool pushed_garbage = false;
            {
                int gr = total_garbage;
                int gt = init_garbage_timer;
                int gr_initial = gr;
                bool was_imminent = (gt <= 0 && gr_initial > 0);
                int gc = 0;
                int prevented = 0;
                if (ar.attack > 0 && gr > 0) {
                    gc = ((int)ar.attack > gr) ? gr : (int)ar.attack;
                    gr -= gc;
                }
                if (clears == 0 && gr > 0) {
                    if (gt <= 0) {
                        push_simulated_garbage(s->board, board_height, gr);
                        gr = 0;
                        pushed_garbage = true;
                    } else {
                        gt--;
                    }
                }
                if (was_imminent) {
                    prevented = pushed_garbage ? gc : gr_initial;
                }
                s->garbage_remaining = gr;
                s->garbage_timer = gt;
                s->garbage_prevented = (float)prevented;
            }

            if (clears == 0 && !pushed_garbage) {
                patch_col_heights_after_place(root_col_heights, swap_piece, pl->rot,
                                              pl->landing_row, pl->col, board_height,
                                              s->col_heights);
            } else {
                compute_col_heights_full(s->board, board_height, s->col_heights);
            }

            latch_unlicensed_cash(s, clears, pl->spin_type, perfect_clear, combo,
                                  mean_col_heights(root_col_heights), ar.attack);
                s->score = evaluate_state(s, board_height, queue, queue_len);
                s->sort_hash = state_hash(s, board_height);

            depth0_placements[depth0_count] = *pl;
            depth0_is_hold[depth0_count] = 1;
            depth0_count++;
            // Emit near-death roots as candidates but don't expand (see no-hold branch).
            if (placement_is_dead(s, board_height) ||
                !beam_within_limits(s, board_height, b2b, &options)) continue;
            next_beam_size++;
        }
    }

    if (want_roots)
        record_root_frontier(root_best, depth0_count, next_beam, next_beam_size);

    // Deterministic dedupe + top-K select.  (Dedupe at depth 0 is safe because two
    // placements that collapse to the same post-state have identical futures -
    // picking either depth0 choice produces the same end state; the total-order
    // tiebreak keeps the canonical one.)
    next_beam_size = finalize_beam(next_beam, next_beam_size, beam_width);

    // Swap beams
    {
        SearchState* tmp = curr_beam;
        curr_beam = next_beam;
        curr_beam_size = next_beam_size;
        next_beam = tmp;
        next_beam_size = 0;
    }

    // ---- Depths 1..search_depth-1 (OpenMP parallel beam expansion) ----
    for (int depth = 1; depth < search_depth; depth++) {
        int next_count = 0;

        #pragma omp parallel
        {
            Placement local_pl[MAX_PLACEMENTS];

            #pragma omp for schedule(dynamic)
            for (int bi = 0; bi < curr_beam_size; bi++) {
                SearchState* parent = &curr_beam[bi];
                int qi = parent->next_queue_idx;
                int np_local;

                if (qi >= queue_len) {
                    // ---- Speculative: branch on remaining bag pieces ----
                    int remaining[7];
                    int n_remaining = bag_get_remaining(parent->bag_seen, remaining);

                    if (n_remaining == 0) {
                        int slot = __atomic_fetch_add(&next_count, 1, __ATOMIC_RELAXED);
                        if (slot < max_next) next_beam[slot] = *parent;
                        continue;
                    }

                    for (int pi = 0; pi < n_remaining; pi++) {
                        int spec_piece = remaining[pi];
                        uint8_t new_bag = bag_consume_piece(parent->bag_seen, spec_piece);

                        np_local = beam_find_placements(
                            parent->board, board_height, spec_piece, local_pl, NULL,
                            max_len, false, exact_locks);
                        for (int i = 0; i < np_local; i++)
                            expand_and_insert(next_beam, &next_count, max_next,
                                parent, board_height, spec_piece, &local_pl[i],
                                parent->hold_piece, qi + 1, new_bag, queue, queue_len,
                                &options);

                        if (parent->hold_piece != PIECE_N) {
                            int held = parent->hold_piece;
                            np_local = beam_find_placements(
                                parent->board, board_height, held, local_pl, NULL,
                                max_len, true, exact_locks);
                            for (int i = 0; i < np_local; i++)
                                expand_and_insert(next_beam, &next_count, max_next,
                                    parent, board_height, held, &local_pl[i],
                                    spec_piece, qi + 1, new_bag, queue, queue_len, &options);
                        }
                    }
                    continue;
                }

                int piece = queue[qi];

                // Place current piece (no hold)
                np_local = beam_find_placements(
                    parent->board, board_height, piece, local_pl, NULL,
                    max_len, false, exact_locks);
                for (int i = 0; i < np_local; i++)
                    expand_and_insert(next_beam, &next_count, max_next,
                        parent, board_height, piece, &local_pl[i],
                        parent->hold_piece, qi + 1, parent->bag_seen, queue, queue_len,
                        &options);

                // Hold swap
                if (parent->hold_piece != PIECE_N) {
                    int held = parent->hold_piece;
                    np_local = beam_find_placements(
                        parent->board, board_height, held, local_pl, NULL,
                        max_len, true, exact_locks);
                    for (int i = 0; i < np_local; i++)
                        expand_and_insert(next_beam, &next_count, max_next,
                            parent, board_height, held, &local_pl[i],
                            piece, qi + 1, parent->bag_seen, queue, queue_len, &options);
                } else if (qi + 1 < queue_len) {
                    int play_piece = queue[qi + 1];
                    np_local = beam_find_placements(
                        parent->board, board_height, play_piece, local_pl, NULL,
                        max_len, true, exact_locks);
                    for (int i = 0; i < np_local; i++)
                        expand_and_insert(next_beam, &next_count, max_next,
                            parent, board_height, play_piece, &local_pl[i],
                            piece, qi + 2, parent->bag_seen, queue, queue_len, &options);
                }
            }
        }

        next_beam_size = (next_count < max_next) ? next_count : max_next;

        if (want_roots)
            record_root_frontier(root_best, depth0_count, next_beam, next_beam_size);

        next_beam_size = finalize_beam(next_beam, next_beam_size, beam_width);

        // Swap beams
        {
            SearchState* tmp = curr_beam;
            curr_beam = next_beam;
            curr_beam_size = next_beam_size;
            next_beam = tmp;
            next_beam_size = 0;
        }
    }

    // ---- Extract best result ----
    if (curr_beam_size == 0) {
        if (have_fallback && !options.keep_bank && options.max_holes < 0) {
            // All placements were pruned as dead - emit the first available placement so
            // the caller always gets a valid action.
            int fp = fallback_piece;
            int norm_col = fallback_pl.col + B2B_PIECES[fp].orientations[fallback_pl.rot].min_col;
            *out_action_index = fallback_is_hold * 160 + fallback_pl.rot * 40
                              + norm_col * 4 + fallback_pl.spin_type;
            beam_write_sequence(&depth0_paths[fallback_is_hold], fallback_pl.bfs_state,
                                fallback_is_hold, max_len, exact_locks, out_best_sequence);
        } else {
            *out_action_index = -1;
            for (int i = 0; i < max_len; i++) out_best_sequence[i] = KEY_PAD;
        }
        free(curr_beam);
        free(next_beam);
        return;
    }

    // Find best state by the SAME total order finalize_beam uses, so the chosen
    // move is deterministic on score ties (curr_beam is already sorted, so this
    // is index 0, but scan explicitly for safety).
    int best_idx = 0;
    for (int i = 1; i < curr_beam_size; i++) {
        if (beam_cmp(&curr_beam[i], &curr_beam[best_idx]) < 0) best_idx = i;
    }

    int d0_idx = curr_beam[best_idx].depth0_placement_idx;
    Placement* best_pl = &depth0_placements[d0_idx];
    int is_hold = depth0_is_hold[d0_idx];

    // Compute action index: hold * 160 + rot * 40 + norm_col * 4 + spin_type
    int played_piece;
    if (!is_hold) {
        played_piece = active_piece;
    } else {
        played_piece = (hold_piece != PIECE_N) ? hold_piece : queue[0];
    }
    int norm_col = best_pl->col + B2B_PIECES[played_piece].orientations[best_pl->rot].min_col;
    *out_action_index = is_hold * 160 + best_pl->rot * 40 + norm_col * 4 + best_pl->spin_type;

    // Reconstruct key sequence
    beam_write_sequence(&depth0_paths[is_hold], best_pl->bfs_state, is_hold,
                        max_len, exact_locks, out_best_sequence);

    // Legal roots retain their descriptors even without a final-frontier descendant.
    if (want_roots) {
        int n = 0;
        for (int ri = 0; ri < depth0_count && n < max_roots; ri++) {
            Placement* rpl = &depth0_placements[ri];
            int rih = depth0_is_hold[ri];
            int rpiece = !rih ? active_piece
                              : ((hold_piece != PIECE_N) ? hold_piece : queue[0]);
            int rcol = rpl->col + B2B_PIECES[rpiece].orientations[rpl->rot].min_col;
            out_root_action_indices[n] = rih * 160 + rpl->rot * 40 + rcol * 4 + rpl->spin_type;
            out_root_scores[n] = root_best[ri];
            if (out_root_landing_rows) out_root_landing_rows[n] = rpl->landing_row;
            beam_write_sequence(&depth0_paths[rih], rpl->bfs_state, rih, max_len,
                                exact_locks, &out_root_sequences[(size_t)n * max_len]);
            n++;
        }
        *out_num_roots = n;
    }

    free(curr_beam);
    free(next_beam);
}

void b2b_search_c(
    const uint16_t* board, int height, int active, int hold,
    const int* queue, int queue_len, int b2b, int combo, int garbage, int push_delay,
    int bag_seen, int depth, int width, int max_len, int* action, int64_t* sequence,
    int max_roots, int* num_roots, int* root_actions, float* root_scores,
    int64_t* root_sequences, int* root_rows
) {
    BeamOptions options = {.max_holes = -1};
    b2b_search_impl(options, board, height, active, hold, queue, queue_len, b2b, combo,
                    garbage, push_delay, bag_seen, depth, width, max_len, action, sequence,
                    max_roots, num_roots, root_actions, root_scores, root_sequences, root_rows);
}

void b2b_search_with_options_c(
    const uint16_t* board, int height, int active, int hold,
    const int* queue, int queue_len, int b2b, int combo, int garbage, int push_delay,
    int bag_seen, int depth, int width, int max_len, int* action, int64_t* sequence,
    int max_roots, int* num_roots, int* root_actions, float* root_scores,
    int64_t* root_sequences, int* root_rows, int exact_locks, int keep_bank, int max_holes
) {
    BeamOptions options = {exact_locks != 0, keep_bank != 0, max_holes};
    b2b_search_impl(options, board, height, active, hold, queue, queue_len, b2b, combo,
                    garbage, push_delay, bag_seen, depth, width, max_len, action, sequence,
                    max_roots, num_roots, root_actions, root_scores, root_sequences, root_rows);
}

// ============================================================
// Simulation helpers: bag RNG (replica of TetrioRandom.py) + garbage queue
// ============================================================

typedef struct {
    int64_t t;
} TetrioRNG;

static int rng_next_int(TetrioRNG* rng) {
    rng->t = (16807 * rng->t) % 2147483647;
    return (int)rng->t;
}

// Tetromino order matching Python: [Z, L, O, S, I, J, T]
static void rng_next_bag(TetrioRNG* rng, int* bag) {
    int base[7] = {PIECE_Z, PIECE_L, PIECE_O, PIECE_S,
                   PIECE_I, PIECE_J, PIECE_T};
    memcpy(bag, base, sizeof(base));
    // Fisher-Yates shuffle (matching Python's while i > 0 loop)
    for (int i = 6; i > 0; i--) {
        int j = (int)((int64_t)(rng_next_int(rng) - 1) * (i + 1) / 2147483646);
        int tmp = bag[i]; bag[i] = bag[j]; bag[j] = tmp;
    }
}

// --- Garbage queue ---

#define MAX_GARB_ENTRIES 32

typedef struct {
    int rows;
    int col;
    int timer;
} GarbEntry;

static void garb_cancel(GarbEntry* gq, int* cnt, int attack) {
    int rem = attack;
    while (rem > 0 && *cnt > 0) {
        if (gq[0].rows <= rem) {
            rem -= gq[0].rows;
            for (int i = 0; i < *cnt - 1; i++) gq[i] = gq[i + 1];
            (*cnt)--;
        } else {
            gq[0].rows -= rem;
            rem = 0;
        }
    }
}

static void garb_tick(GarbEntry* gq, int cnt) {
    for (int i = 0; i < cnt; i++) {
        if (gq[i].timer > 0) gq[i].timer--;
    }
}

static bool garb_push_one(uint16_t* board, int bh, GarbEntry* gq, int* cnt) {
    if (*cnt <= 0 || gq[0].timer > 0) return false;
    uint16_t full = (1 << BOARD_COLS) - 1;
    int rows = gq[0].rows;
    if (rows > bh) rows = bh;
    int col = gq[0].col;
    for (int r = 0; r < bh - rows; r++) board[r] = board[r + rows];
    uint16_t garb_row = full & ~(1 << col);
    for (int r = bh - rows; r < bh; r++) board[r] = garb_row;
    for (int i = 0; i < *cnt - 1; i++) gq[i] = gq[i + 1];
    (*cnt)--;
    return true;
}

static void garb_push_all(uint16_t* board, int bh, GarbEntry* gq, int* cnt) {
    while (garb_push_one(board, bh, gq, cnt)) {}
}

static int garb_total(const GarbEntry* gq, int cnt) {
    int t = 0;
    for (int i = 0; i < cnt; i++) t += gq[i].rows;
    return t;
}

static bool is_perfect_clear(const uint16_t* board, int height, bool four_wide) {
    uint16_t mask = four_wide ? (uint16_t)~FOUR_WIDE_WALL_MASK : UINT16_MAX;
    for (int r = 0; r < height; r++) {
        if (board[r] & mask) return false;
    }
    return true;
}

// Apply one placement to a plain-occupancy bitboard and score it - the deterministic
// core of PyTetrisEnv._lock_piece + Scorer.judge, reused by the MCTS placement step.
// `board` is in/out (length board_height, plain occupancy, no GARB markers); it is
// mutated to the post-lock, post-clear board. `norm_col` is the dense-action column
// (pl->col + min_col); `landing_row` is the BFS lock row; `spin_type` is the enumerator's
// classification. Garbage / stats / reward stay in Python.
void b2b_lock_score_c(uint16_t* board, int board_height,
                      int piece_type, int rot, int norm_col, int landing_row,
                      int spin_type, int b2b, int combo, int four_wide,
                      int* out_clears, float* out_attack,
                      int* out_new_b2b, int* out_new_combo) {
    b2b_init_pieces();

    int col = norm_col - B2B_PIECES[piece_type].orientations[rot].min_col;
    lock_piece_on_board(board, board_height, piece_type, rot, landing_row, col);
    int clears = clear_lines(board, board_height);

    bool perfect_clear = clears && is_perfect_clear(board, board_height, four_wide);
    AttackResult ar = compute_attack(clears, spin_type, b2b, combo, perfect_clear);
    *out_clears = clears;
    *out_attack = ar.attack;
    *out_new_b2b = ar.new_b2b;
    *out_new_combo = ar.new_combo;
}


static int count_enclosed_cells(const uint16_t* board, int height) {
    return count_board_enclosed_cells(board, BOARD_ROWS, BOARD_ROWS - height);
}

// Zero-garbage rollout batches

#define SURVIVAL_LOCK_CAPACITY (BFS_STATE_SPACE * 4)

static int survival_lock_paths(const uint16_t* board, int piece, bool swap,
                               LockPath* locks) {
    int count = enumerate_lock_paths_c(board, piece, SPAWN_ROW, 3, swap, false,
                                       SURVIVAL_LOCK_CAPACITY, locks);
    if (count < 0) return count;

    LockPath direct[BOARD_COLS];
    int direct_count = enumerate_lock_paths_c(board, piece, SPAWN_ROW, 3, swap,
                                              true, BOARD_COLS, direct);
    if (direct_count < 0) return direct_count;
    for (int i = 0; i < direct_count; i++) {
        const LockPath* path = &direct[i];
        int seen = 0;
        while (seen < count) {
            const LockPath* other = &locks[seen];
            if (other->rotation == path->rotation && other->norm_col == path->norm_col &&
                other->landing_row == path->landing_row && other->spin == path->spin)
                break;
            seen++;
        }
        if (seen < count) continue;

        int insert = count;
        while (insert > 0) {
            const LockPath* other = &locks[insert - 1];
            int cmp = path->length - other->length;
            if (cmp == 0) cmp = memcmp(path->keys, other->keys, (size_t)path->length);
            if (cmp >= 0) break;
            locks[insert--] = *other;
        }
        locks[insert] = *path;
        count++;
    }
    return count;
}

int64_t survival_rollout_c(const uint16_t* boards, const int32_t* pieces,
                           const int32_t* banks, const int32_t* combos, int states,
                           int max_holes, int64_t capacity, int64_t* offsets,
                           int8_t* moves, int8_t* keys, uint16_t* afterboards,
                           int32_t* effects, int8_t* next_pieces, float* board_cost) {
    if (!b2b_initialized) b2b_init_pieces();
    LockPath locks[2][SURVIVAL_LOCK_CAPACITY + BOARD_COLS];
    int64_t total = 0;
    offsets[0] = 0;
    for (int s = 0; s < states; s++) {
        const uint16_t* board = boards + (size_t)s * BOARD_ROWS;
        const int32_t* queue = pieces + (size_t)s * 7;
        int played[2] = {queue[0], queue[1] ? queue[1] : queue[2]};
        int counts[2] = {0, 0}, index[2] = {0, 0};
        for (int swap = 0; swap < 2; swap++) {
            if (swap && queue[0] == queue[1]) continue;
            counts[swap] = survival_lock_paths(board, played[swap], swap, locks[swap]);
            if (counts[swap] < 0) return -1;
        }

        int64_t first = total;
        total += counts[0] + counts[1];
        offsets[s + 1] = total;
        if (total > capacity) continue;

        for (int64_t i = first; i < total; i++) {
            bool swap = index[0] == counts[0] ||
                (index[1] < counts[1] &&
                 locks[1][index[1]].length <= locks[0][index[0]].length);
            const LockPath* lock = &locks[swap][index[swap]++];
            int8_t* move = moves + i * 5;
            move[0] = swap;
            move[1] = lock->rotation;
            move[2] = lock->norm_col;
            move[3] = lock->landing_row;
            move[4] = lock->spin;
            int8_t* path = keys + i * LOCK_MAX_KEYS;
            memcpy(path, lock->keys, (size_t)lock->length);
            memset(path + lock->length, KEY_PAD, LOCK_MAX_KEYS - lock->length);

            uint16_t* after = afterboards + i * BOARD_ROWS;
            memcpy(after, board, BOARD_ROWS * sizeof(*after));
            int32_t* result = effects + i * 5;
            float attack;
            b2b_lock_score_c(after, BOARD_ROWS, played[swap], lock->rotation,
                             lock->norm_col, lock->landing_row, lock->spin,
                             banks[s], combos[s], false, &result[2], &attack, &result[0],
                             &result[1]);
            if (!(attack < (float)INT32_MAX)) return -1;
            int height = max_stack_height_c(after, BOARD_ROWS);
            int holes = count_enclosed_cells(after, height);
            result[3] = (int32_t)attack;
            result[4] = board_topped_out(after, BOARD_ROWS) ||
                        (max_holes >= 0 && holes > max_holes);

            int8_t heights[BOARD_COLS];
            compute_col_heights_full(after, BOARD_ROWS, heights);
            int cost = 8 * holes + heights[0];
            for (int c = 1; c < BOARD_COLS; c++)
                cost += heights[c] + 2 * abs(heights[c] - heights[c - 1]);
            board_cost[i] = (float)cost;

            int draw = 2 + (swap && queue[1] == PIECE_N);
            int8_t* next = next_pieces + i * 7;
            next[0] = queue[draw];
            next[1] = swap ? queue[0] : queue[1];
            for (int j = 2; j < 7; j++) {
                int revealed = draw + j - 1;
                next[j] = revealed < 7 ? queue[revealed] : -1;
            }
        }
    }
    return total;
}

// Washing Machine planning

typedef struct {
    uint16_t board[BOARD_ROWS];
    int draw, hold, bank, combo, first_wash;
    bool root_clear;
    float credit, score;
    uint64_t hash;
    LockPath root;
} WashNode;

static int wash_order(const void* lhs, const void* rhs) {
    const WashNode *a = lhs, *b = rhs;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    if (a->hash != b->hash) return a->hash < b->hash ? -1 : 1;
    return memcmp(a->root.keys, b->root.keys, LOCK_MAX_KEYS);
}

// A bridge above a three-cell gap can clear away beneath an isolated cap.
static int wash_potential(const WashNode* node, const int* draws, int top) {
    const uint16_t* b = node->board;
    int supply = 1 << node->hold;
    for (int i = node->draw; i < 6; i++) supply |= 1 << draws[i];
    int best = 0;
    unsigned above = 0;
    for (int y = top < 4 ? 3 : top - 1; y <= BOARD_ROWS - 2; y++) {
        unsigned base = y + 2 == BOARD_ROWS ? 1023 : b[y + 2];
        unsigned gap = (base >> 1) & (base << 1) & 0x1fe;
        unsigned blocked = above | b[y + 1];
        gap &= ~(blocked | (blocked >> 1) | (blocked << 1));
        for (; gap; gap &= gap - 1) {
            int x = __builtin_ctz(gap);
            int center = 1 << x, span = 7 << (x - 1);
            if (b[y - 1] & span) {
                if ((b[y - 1] & span) == center && (b[y] & center)) {
                    int score = 10 * __builtin_popcount(b[y])
                        + 7 * __builtin_popcount(b[y + 1]);
                    if (score > best) best = score;
                }
                continue;
            }
            // A flat J or L can bridge two cells from the adjacent ledge.
            for (int d = -1; d <= 1; d += 2) {
                int end = x + 2 * d;
                if (end < 0 || end >= BOARD_COLS) continue;
                int ledge = 1 << end;
                int bridge = 7 << (d > 0 ? x : end);
                if (!(b[y + 1] & ledge) || ((above | b[y - 1] | b[y]) & bridge))
                    continue;
                int builder = d > 0 ? PIECE_J : PIECE_L;
                int finisher = d > 0 ? PIECE_L : PIECE_J;
                int score = 5 * __builtin_popcount(b[y + 1])
                    + 6 * __builtin_popcount(b[y]);
                if (supply & (1 << builder)) score += 18;
                int wall = x - 2 * d;
                if (wall < 0 || wall >= BOARD_COLS ||
                    ((b[y - 3] | b[y - 2]) & (1 << wall))) {
                    score += 12;
                    if (supply & (1 << finisher)) score += 18;
                }
                if (score > best) best = score;
            }
            bool isolated = (b[y] & span) == center;
            int score = 4 * __builtin_popcount(b[y + 1]);
            if (isolated) score += 80;
            else {
                score += 3 * __builtin_popcount(b[y]);
                if (b[y] & span) score += 12;
            }
            for (int d = -1; d <= 1; d += 2) {
                int piece = d == 1 ? PIECE_L : PIECE_J;
                int col = x - 2 * d;
                int wall = col < 0 || col >= BOARD_COLS ? 0 : 1 << col;
                bool ready = !wall || ((b[y - 2] | b[y - 1]) & wall);
                int value = score + (ready ? 20 : 0) + !!(b[y] & wall) * 6;
                if (supply & (1 << piece)) value += 15;
                if (isolated && ready && node->draw < 6 &&
                    (draws[node->draw] == piece || node->hold == piece))
                    value += 35;
                if (value > best) best = value;
            }
        }
        above |= b[y - 1];
    }
    return best;
}

static bool wash_score(WashNode* child, const WashNode* parent, const int* draws,
                       int piece, bool swap, const LockPath* path, bool orbit,
                       int ply, int pending, bool building) {
    *child = *parent;
    if (ply == 1) child->root = *path;
    if (swap) child->hold = draws[parent->draw];
    child->draw += 1 + (swap && !parent->hold);
    int lines;
    float attack;
    b2b_lock_score_c(child->board, BOARD_ROWS, piece, path->rotation,
                     path->norm_col, path->landing_row, path->spin, parent->bank,
                     parent->combo, false, &lines, &attack, &child->bank, &child->combo);
    if (board_topped_out(child->board, BOARD_ROWS)) return false;

    int height = max_stack_height_c(child->board, BOARD_ROWS);
    int top = BOARD_ROWS - height, holes = 0, rough = 0;
    unsigned seen = 0;
    for (int r = top; r < BOARD_ROWS; r++) {
        unsigned row = child->board[r];
        holes += __builtin_popcount(seen & ~row);
        seen |= row;
        rough += __builtin_popcount((seen ^ (seen >> 1)) & 511);
    }
    if (holes > 50 && count_enclosed_cells(child->board, height) > 50) return false;

    int pressure = height + pending;
    if (ply == 1) child->root_clear = lines > 0;
    if (ply == 1 && pending && !lines && pressure >= 22)
        child->credit -= 2000;
    if (orbit) {
        if (!lines && (!building || pressure >= 9)) return false;
        if (!child->first_wash) child->first_wash = ply;
        child->credit += 500 - 35 * ply;
    }
    child->credit += building ? 6 * attack + 2 * lines : 9 * attack + 6 * lines;
    if (ply == 1 && pending) child->credit += 10 * (lines > 0) + 5 * attack;
    int risk = pressure > 10 ? pressure - 10 : 0;
    int setup = building && pressure < 16
        ? wash_potential(child, draws, top) : 0;
    if (setup && (child->hold == PIECE_J || child->hold == PIECE_L)) setup += 16;
    child->score = child->credit + setup + 3 * (child->bank >= 0)
        - 3 * height - 11 * holes - 2 * rough - 4 * risk * risk;
    child->hash = state_hash_rows(child->board, BOARD_ROWS, child->bank,
                                  child->combo, child->hold, child->draw, 0, 0, 0);
    return true;
}

int washing_bottom_search_c(const uint16_t* board, const int32_t* pieces, int bank,
                            int combo, int pending, int width, int depth, bool pursue,
                            double seconds, int max_keys, int8_t* keys, int32_t* info) {
    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    if (width < 1 || width > 512 || depth < 1 || depth > 6) return -1;
    const int draws[] = {pieces[0], pieces[2], pieces[3], pieces[4], pieces[5],
                         pieces[6]};
    double deadline = seconds > 0 ? omp_get_wtime() + seconds : INFINITY;
    int capacity = width * 96;
    WashNode* beam = calloc(width, sizeof(WashNode));
    WashNode* next = malloc(capacity * sizeof(WashNode));
    int result = -1;
    if (!beam || !next) goto done;
    memcpy(beam->board, board, sizeof(beam->board));
    beam->bank = bank;
    beam->combo = combo;
    beam->hold = pieces[1];
    bool building = pursue && max_stack_height_c(board, BOARD_ROWS) + pending < 10;
    int retained = 1;
    LockPath paths[SURVIVAL_LOCK_CAPACITY + BOARD_COLS - 2];
    result = 0;
    if (!pieces[1] && depth > 5) depth = 5;
    for (int ply = 1; ply <= depth; ply++) {
        int count = 0;
        for (int i = 0; i < retained; i++) {
            if (ply > 1 && omp_get_wtime() >= deadline) goto done;
            const WashNode* parent = &beam[i];
            int draw = parent->draw;
            if (draw == 6) continue;
            bool clear_chain = ply == 1 || (ply == 2 && parent->root_clear);
            bool finish = building || (pursue && clear_chain);
            for (int swap = 0; swap < 2; swap++) {
                if (swap && (parent->hold == draws[draw] ||
                             (!parent->hold && draw == 5))) continue;
                int piece = !swap ? draws[draw] :
                    (parent->hold ? parent->hold : draws[draw + 1]);
                int normal = enumerate_lock_paths_c(parent->board, piece, SPAWN_ROW,
                    3, swap, false, SURVIVAL_LOCK_CAPACITY, paths);
                if (normal < 0) { result = -1; goto done; }
                int size = normal;
                if (finish && (piece == PIECE_J || piece == PIECE_L)) {
                    for (int x = 1; x < BOARD_COLS - 1; x++) {
                        int y = 0;
                        while (y < BOARD_ROWS && !(parent->board[y] & (1 << x))) y++;
                        if (y < SPAWN_ROW + 3 || y >= BOARD_ROWS - 1) continue;
                        int span = 7 << (x - 1);
                        if (((parent->board[y - 1] | parent->board[y + 1]) & span) ||
                            (parent->board[y] & span) != (1 << x)) continue;
                        if (washing_lock_c(parent->board, piece, SPAWN_ROW,
                                           swap, y, x, &paths[size]))
                            size++;
                    }
                }
                if (count + size > capacity) {
                    capacity = 2 * (count + size);
                    WashNode* grown = realloc(next, capacity * sizeof(WashNode));
                    if (!grown) { result = -1; goto done; }
                    next = grown;
                }
                for (int j = 0; j < size; j++) {
                    if (wash_score(&next[count], parent, draws, piece, swap,
                                   &paths[j], j >= normal, ply, pending, building))
                        count++;
                }
            }
        }
        if (!count) break;
        qsort(next, count, sizeof(WashNode), wash_order);
        retained = 0;
        for (int j = 0; j < count && retained < width; j++) {
            if (j && next[j].hash == next[j - 1].hash) continue;
            beam[retained++] = next[j];
        }
        // Repeat the verified bottom-to-bottom circuit before the single hard drop.
        int repeat = beam->first_wash == 1 ? 6 : 0;
        int length = beam->root.length;
        result = length + repeat;
        if (result > max_keys) { result = -1; goto done; }
        memcpy(keys, beam->root.keys, length - 1);
        memcpy(keys + length - 1, beam->root.keys + length - 1 - repeat, repeat + 1);
        info[0] = beam->first_wash;
        info[1] = ply;
    }
done:
    free(beam);
    free(next);
    return result;
}

// Bounded public perfect-clear search

#define PC_MAX_LOCKS 5
#define PC_CACHE_SIZE (1u << 14)

typedef struct {
    int8_t move[5];
    int8_t keys[LOCK_MAX_KEYS];
    int32_t effects[5];
} PCStep;

typedef struct {
    uint16_t board[BOARD_ROWS];
    int active, hold, draw, bank, combo, remaining;
    int64_t attack;
} PCCacheEntry;

typedef struct {
    const int32_t* pieces;
    LockPath* locks;
    PCCacheEntry* cache;
    int depth, max_holes, limit;
    int64_t nodes, max_nodes, best_value;
    double stop;
    PCStep path[PC_MAX_LOCKS], best[PC_MAX_LOCKS];
} PCSearch;

static bool pc_limit_reached(PCSearch* search) {
    if (search->nodes >= search->max_nodes) search->limit = 1;
    else if (search->stop < INFINITY && omp_get_wtime() >= search->stop)
        search->limit = 2;
    return search->limit != 0;
}

static bool pc_board_bound(const uint16_t* board, int cells, int remaining) {
    int total = cells + 4 * remaining;
    if (total % BOARD_COLS || total > 4 * remaining * BOARD_COLS) return false;
    int rows = 0;
    for (int r = 0; r < BOARD_ROWS; r++) rows += board[r] != 0;
    return rows <= total / BOARD_COLS;
}

static bool pc_cached(PCSearch* search, const uint16_t* board, int active, int hold,
                      int draw, int bank, int combo, int remaining, int64_t attack) {
    if (!search->cache) return false;
    uint64_t hash = state_hash_rows(board, BOARD_ROWS, bank, combo,
                                    hold, draw, 0, 0, 0);
    PCCacheEntry* found = &search->cache[hash & (PC_CACHE_SIZE - 1)];
    if (found->remaining == remaining && found->active == active &&
        found->hold == hold && found->draw == draw &&
        found->bank == bank && found->combo == combo && found->attack >= attack &&
        memcmp(found->board, board, sizeof(found->board)) == 0)
        return true;
    memcpy(found->board, board, sizeof(found->board));
    found->active = active;
    found->hold = hold;
    found->draw = draw;
    found->bank = bank;
    found->combo = combo;
    found->remaining = remaining;
    found->attack = attack;
    return false;
}

static void pc_search(PCSearch* search, const uint16_t* board, int active, int hold,
                      int draw, int bank, int combo, int cells, int64_t attack,
                      int ply) {
    int remaining = search->depth - ply;
    if (pc_cached(search, board, active, hold, draw, bank, combo, remaining, attack) ||
        pc_limit_reached(search)) return;

    LockPath* locks[2] = {
        search->locks + (2 * ply) * SURVIVAL_LOCK_CAPACITY,
        search->locks + (2 * ply + 1) * SURVIVAL_LOCK_CAPACITY,
    };
    int played[2] = {active, hold ? hold : search->pieces[draw]};
    int count[2] = {0, 0}, index[2] = {0, 0};
    for (int swap = 0; swap < 2; swap++) {
        if (swap && active == hold) continue;
        count[swap] = enumerate_lock_paths_c(board, played[swap], SPAWN_ROW, 3,
                                             swap, false, SURVIVAL_LOCK_CAPACITY,
                                             locks[swap]);
        if (count[swap] < 0) {
            search->limit = -1;
            return;
        }
    }

    while (index[0] < count[0] || index[1] < count[1]) {
        if (pc_limit_reached(search)) return;
        search->nodes++;
        bool swap = index[0] == count[0] ||
            (index[1] < count[1] &&
             locks[1][index[1]].length <= locks[0][index[0]].length);
        const LockPath* lock = &locks[swap][index[swap]++];
        uint16_t after[BOARD_ROWS];
        memcpy(after, board, sizeof(after));
        int lines, next_bank, next_combo;
        float earned;
        b2b_lock_score_c(after, BOARD_ROWS, played[swap], lock->rotation,
                         lock->norm_col, lock->landing_row, lock->spin, bank, combo,
                         false, &lines, &earned, &next_bank, &next_combo);
        if (!(earned < (float)INT32_MAX)) {
            search->limit = -1;
            return;
        }
        int after_cells = cells + 4 - BOARD_COLS * lines;
        if (next_bank < bank || !pc_board_bound(after, after_cells, remaining - 1) ||
            board_topped_out(after, BOARD_ROWS)) continue;

        int height = max_stack_height_c(after, BOARD_ROWS);
        if (search->max_holes >= 0 &&
            height * BOARD_COLS - after_cells > search->max_holes &&
            count_enclosed_cells(after, height) > search->max_holes) continue;

        int64_t total_attack = attack + (int32_t)earned;
        PCStep* step = &search->path[ply];
        *step = (PCStep){
            .move = {swap, lock->rotation, lock->norm_col,
                     lock->landing_row, lock->spin},
            .effects = {next_bank, next_combo, lines, (int32_t)earned, 0},
        };
        memcpy(step->keys, lock->keys, (size_t)lock->length);
        memset(step->keys + lock->length, KEY_PAD, LOCK_MAX_KEYS - lock->length);

        if (remaining == 1) {
            int64_t value = total_attack + (next_bank >= 4 ? next_bank : 0);
            if (height == 0 && value > search->best_value) {
                search->best_value = value;
                memcpy(search->best, search->path,
                       (size_t)search->depth * sizeof(PCStep));
            }
        } else {
            int next_active = draw + (swap && hold == PIECE_N);
            pc_search(search, after, search->pieces[next_active], swap ? active : hold,
                      next_active + 1, next_bank, next_combo, after_cells, total_attack,
                      ply + 1);
            if (search->limit) return;
        }
    }
}

int public_pc_solve_c(const uint16_t* board, const int32_t* pieces, int bank, int combo,
                      int max_locks, int max_holes, int64_t max_nodes, double seconds,
                      int64_t* nodes, int* limit, int8_t* moves, int8_t* keys,
                      int32_t* effects) {
    *nodes = 0;
    *limit = 0;
    if (max_locks < 1 || max_locks > PC_MAX_LOCKS) return -1;

    int cells = 0;
    for (int r = 0; r < BOARD_ROWS; r++) cells += __builtin_popcount(board[r]);
    int depth = 1;
    while (depth <= max_locks && (cells + 4 * depth) % BOARD_COLS) depth++;
    if (depth > max_locks || !pc_board_bound(board, cells, depth) ||
        board_topped_out(board, BOARD_ROWS)) return 0;
    int height = max_stack_height_c(board, BOARD_ROWS);
    if (max_holes >= 0 && height * BOARD_COLS - cells > max_holes &&
        count_enclosed_cells(board, height) > max_holes) return 0;

    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();
    PCSearch search = {
        .pieces = pieces,
        .depth = depth,
        .max_holes = max_holes,
        .max_nodes = max_nodes,
        .best_value = -1,
        .stop = seconds < 0.0 ? INFINITY : omp_get_wtime() + seconds,
    };
    size_t lock_capacity = (size_t)depth * 2 * SURVIVAL_LOCK_CAPACITY;
    search.locks = malloc(lock_capacity * sizeof(LockPath));
    if (!search.locks) return -1;
    search.cache = calloc(PC_CACHE_SIZE, sizeof(PCCacheEntry));
    pc_search(&search, board, pieces[0], pieces[1], 2, bank, combo, cells, 0, 0);
    free(search.locks);
    free(search.cache);
    *nodes = search.nodes;
    *limit = search.limit;
    if (search.limit < 0) return -1;
    if (search.best_value < 0) return 0;
    for (int i = 0; i < depth; i++) {
        memcpy(moves + i * 5, search.best[i].move, sizeof(search.best[i].move));
        memcpy(keys + i * LOCK_MAX_KEYS, search.best[i].keys,
               sizeof(search.best[i].keys));
        memcpy(effects + i * 5, search.best[i].effects, sizeof(search.best[i].effects));
    }
    return depth;
}

// Public-preview beam

#define PREVIEW_PIECES 5
#define PREVIEW_MAX_WIDTH 128

typedef struct {
    float attack, surplus, combo, pc, geometry, risk, spin, chain;
    const uint64_t* pc_keys;
    const uint32_t* pc_values;
    size_t pc_count;
    int pc_height;
    float pc_scale, t_clear, t_waste;
} PreviewWeights;

static const PreviewWeights PREVIEW_DEFAULT = {
    .attack = 24.0f, .geometry = 1.0f, .risk = 1.0f, .spin = 1.0f, .chain = 1.0f,
};

// Geometric completion potential in the low-board reverse table.
static float preview_pc_potential(const PreviewWeights* weights, const uint16_t* board,
                                  int height, int hold, int draw, const int* queue) {
    if (!weights->pc_scale || !height || height > weights->pc_height) return 0.0f;
    uint64_t key = 0;
    for (int r = BOARD_ROWS - height; r < BOARD_ROWS; r++)
        key = (key << BOARD_COLS) | board[r];
    size_t lo = 0, hi = weights->pc_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (weights->pc_keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo == weights->pc_count || weights->pc_keys[lo] != key) return 0.0f;
    uint32_t value = weights->pc_values[lo];
    int locks = value & 255, credit = (value >> 8) & 255;
    int first = (value >> 16) & 127, recipes = value >> 24;
    int playable = hold ? (1 << (hold - 1)) : 0;
    if (draw < PREVIEW_PIECES) playable |= 1 << (queue[draw] - 1);
    if (!hold && draw + 1 < PREVIEW_PIECES) playable |= 1 << (queue[draw + 1] - 1);
    float supply = (playable & first) ? 1.0f : 0.0f;
    if (!supply && (draw >= PREVIEW_PIECES || (!hold && draw + 1 >= PREVIEW_PIECES)))
        supply = (float)__builtin_popcount((unsigned int)first) / 7.0f;
    int rows = (__builtin_popcountll(key) + 4 * locks) / BOARD_COLS;
    float extra = fmaxf(0.0f, credit - 2.0f * rows + 1.0f);
    float breadth = fminf(1.0f, (float)recipes / (1 << (locks - 1)));
    return weights->pc_scale * supply * breadth * extra;
}

static bool preview_place(SearchState* child, const SearchState* parent,
                          int piece, const LockPath* lock, int new_hold,
                          int next_queue_index, int initial_bank, int max_holes,
                          const int* queue, const PreviewWeights* weights) {
    *child = *parent;
    const PieceOrientation* ori = &B2B_PIECES[piece].orientations[lock->rotation];
    lock_piece_on_board(child->board, BOARD_ROWS, piece, lock->rotation,
                       lock->landing_row, lock->norm_col - ori->min_col);
    int clears = clear_lines(child->board, BOARD_ROWS);
    int height = max_stack_height_c(child->board, BOARD_ROWS);
    AttackResult attack = compute_attack(clears, lock->spin, parent->b2b,
                                         parent->combo, height == 0);
    if (attack.new_b2b < parent->b2b || board_topped_out(child->board, BOARD_ROWS))
        return false;

    int upcoming[PREVIEW_PIECES + 1], num_upcoming = 0;
    if (weights->spin || weights->chain) {
        if (new_hold != PIECE_N) upcoming[num_upcoming++] = new_hold;
        for (int i = next_queue_index; i < PREVIEW_PIECES; i++)
            upcoming[num_upcoming++] = queue[i];
    }

    compute_col_heights_full(child->board, BOARD_ROWS, child->col_heights);
    BoardStats stats = compute_board_stats(child->board, BOARD_ROWS, upcoming,
                                           num_upcoming, child->col_heights);
    if (max_holes >= 0 && stats.holes &&
        count_enclosed_cells(child->board, height) > max_holes)
        return false;

    child->b2b = attack.new_b2b;
    child->combo = attack.new_combo;
    child->total_attack += attack.attack;
    child->pieces_placed++;
    child->rows_cleared += clears;
    if (weights->combo && attack.b2b_maintaining && parent->combo > 0) {
        AttackResult base = compute_attack(clears, lock->spin, parent->b2b,
                                           -1, height == 0);
        child->preview_combo_uplift += (int)(attack.attack - base.attack);
    }
    child->preview_perfect_clears += clears > 0 && height == 0;
    if (piece == PIECE_T) {
        bool full = clears > 0 && lock->spin == SPIN_T_FULL;
        child->preview_t_clears += full;
        child->preview_t_waste += !full && height != 0;
    }
    child->hold_piece = new_hold;
    child->next_queue_idx = next_queue_index;
    child->sort_hash = state_hash(child, BOARD_ROWS);

    int banked = (child->b2b >= 4 ? child->b2b : 0) - initial_bank;
    float height_ratio = (float)height / HEIGHT_REF;
    float credit = child->total_attack + banked;
    child->score = weights->attack * credit
        + 5.0f * (child->b2b >= 0)
        - weights->geometry * W_AVG_HEIGHT * stats.avg_height
        - weights->geometry * W_BUMPINESS * stats.bumpiness_exempted
        - weights->geometry * W_HOLES * stats.holes
        - weights->geometry * W_HOLE_CEILING * stats.hole_ceiling_weight
        - weights->risk * W_HEIGHT_QUARTIC
            * height_ratio * height_ratio * height_ratio * height_ratio
        + weights->spin * W_IMMOBILE_CLEAR * stats.immobile_clearing_placements
        + weights->spin * W_IMMOBILE_LINES * stats.immobile_clearable_lines
        + weights->chain * W_CHAIN[stats.chain_len]
        + weights->surplus * (credit - 2.0f * child->rows_cleared)
        + weights->combo * child->preview_combo_uplift
        + weights->t_clear * child->preview_t_clears
        - weights->t_waste * child->preview_t_waste
        + weights->pc * child->preview_perfect_clears
        + preview_pc_potential(weights, child->board, height, new_hold,
                               next_queue_index, queue);
    if (height >= HEIGHT_REF - NEAR_DEATH_ZONE)
        child->score -= W_NEAR_DEATH * (height - HEIGHT_REF + NEAR_DEATH_ZONE + 1);
    return true;
}

static int preview_scores(const uint16_t* board, int active, int hold,
                         const int* queue, int b2b, int combo, int max_holes,
                         const int* roots, int num_roots, int depth, int width,
                         double seconds, float* scores, const PreviewWeights* weights) {
    if (depth < 1 || depth > PREVIEW_PIECES || width < 1 || width > PREVIEW_MAX_WIDTH)
        return 0;
    if (!b2b_initialized) b2b_init_pieces();
    if (!zobrist_initialized) zobrist_init();

    double stop = seconds < 0.0 ? INFINITY : omp_get_wtime() + seconds;
    int capacity = width * SURVIVAL_LOCK_CAPACITY * 2;
    if (capacity < num_roots) capacity = num_roots;
    SearchState* current = malloc((size_t)capacity * sizeof(SearchState));
    SearchState* next = malloc((size_t)capacity * sizeof(SearchState));
    int completed_depth = 0;
    if (!current || !next) goto done;

    SearchState start = {.b2b = b2b, .combo = combo};
    memcpy(start.board, board, sizeof(start.board));
    int initial_bank = b2b >= 4 ? b2b : 0;
    int count = 0;
    for (int i = 0; i < num_roots; i++) {
        if (omp_get_wtime() >= stop) goto done;
        const int* root = roots + i * 5;
        bool swap = root[0];
        LockPath lock = {root[1], root[2], root[3], root[4], 0, {0}};
        int piece = swap ? (hold != PIECE_N ? hold : queue[0]) : active;
        if (preview_place(&current[count], &start, piece, &lock,
                          swap ? active : hold, swap && hold == PIECE_N,
                          initial_bank, max_holes, queue, weights)) {
            current[count++].depth0_placement_idx = i;
        }
    }

    LockPath locks[SURVIVAL_LOCK_CAPACITY];
    for (int ply = 1; ply <= depth && count > 0; ply++) {
        record_root_frontier(scores, num_roots, current, count);
        completed_depth = ply;
        if (ply == depth || omp_get_wtime() >= stop) break;
        int retained = finalize_beam(current, count, width);
        count = 0;
        for (int i = 0; i < retained; i++) {
            const SearchState* parent = &current[i];
            int draw = parent->next_queue_idx;
            int active_now = queue[draw];
            for (int swap = 0; swap <= 1; swap++) {
                if (swap && active_now == parent->hold_piece) continue;
                bool empty_swap = swap && parent->hold_piece == PIECE_N;
                int piece = swap ? (empty_swap ? queue[draw + 1] : parent->hold_piece)
                                 : active_now;
                int num_locks = enumerate_lock_paths_c(parent->board, piece, SPAWN_ROW,
                                                       3, swap, false,
                                                       SURVIVAL_LOCK_CAPACITY, locks);
                for (int j = 0; j < num_locks; j++) {
                    if (omp_get_wtime() >= stop) goto done;
                    if (preview_place(&next[count], parent, piece, &locks[j],
                                      swap ? active_now : parent->hold_piece,
                                      draw + 1 + empty_swap, initial_bank,
                                      max_holes, queue, weights))
                        count++;
                }
            }
        }
        SearchState* scratch = current;
        current = next;
        next = scratch;
    }

done:
    free(current);
    free(next);
    return completed_depth;
}

int b2b_preview_scores_c(const uint16_t* board, int active, int hold,
                         const int* queue, int b2b, int combo, int max_holes,
                         const int* roots, int num_roots, int depth, int width,
                         double seconds, float* scores) {
    return preview_scores(board, active, hold, queue, b2b, combo, max_holes,
                          roots, num_roots, depth, width, seconds, scores,
                          &PREVIEW_DEFAULT);
}

int b2b_preview_scores_weighted_c(const uint16_t* board, int active, int hold,
                                  const int* queue, int b2b, int combo, int max_holes,
                                  const int* roots, int num_roots, int depth, int width,
                                  double seconds, float* scores, const float* profile) {
    PreviewWeights weights = {profile[0], profile[1], profile[2], profile[3],
                              profile[4], profile[5], profile[6], profile[7]};
    return preview_scores(board, active, hold, queue, b2b, combo, max_holes,
                          roots, num_roots, depth, width, seconds, scores, &weights);
}

int b2b_preview_scores_guided_c(const uint16_t* board, int active, int hold,
                             const int* queue, int b2b, int combo, int max_holes,
                             const int* roots, int num_roots, int depth, int width,
                             double seconds, float* scores, const float* profile,
                             const uint64_t* keys, const uint32_t* values,
                             size_t records, int max_height, float scale) {
    if (max_height < 1 || max_height > 6 || !keys || !values) return 0;
    PreviewWeights weights = {profile[0], profile[1], profile[2], profile[3],
                              profile[4], profile[5], profile[6], profile[7],
                              keys, values, records, max_height, scale, profile[8], profile[9]};
    return preview_scores(board, active, hold, queue, b2b, combo, max_holes,
                          roots, num_roots, depth, width, seconds, scores, &weights);
}

// Fully-C MCTS simulation engine, OpenMP-threaded across games.
// Scalar search combines configured attack credit, potentials, and death penalties.
// Attack/risk search rewards only B2B-building attack and gates on own-death curves.
// Committed N/W/Q and risk sums exclude virtual visits. Python supplies batched neural
// evaluations, root noise, and final temperature sampling.

// Reentrant env-pathfinder enumeration (pathfinder.c, linked into this extension).
void find_placement_candidates_c(const uint16_t* board_rows, int board_height,
                                 int piece_type, int start_row, int start_col, int start_rot,
                                 int max_len, int is_hold,
                                 int64_t* out_sequences, int32_t* out_landing_rows);
// Every unique resting placement (rot, norm_col, landing_row, spin); returns count written.
int find_unique_placements_c(const uint16_t* board_rows, int board_height,
                             int piece_type, int start_row, int start_col, int start_rot,
                             int max_len, int is_hold, int max_out,
                             int32_t* out_rot, int32_t* out_norm_col,
                             int32_t* out_landing_row, int32_t* out_spin,
                             int64_t* out_sequences);

// Keep in sync with MCTS_CANDIDATE_CAPACITY / MCTS_BRANCH_CAPACITY (Python).
#define MCAP 128          // candidate capacity (slots)
#define MBRANCH 64        // per-branch cap (no-hold 0..63, hold 64..127)
#define MENUM_MAX 512     // enum scratch capacity per branch
#define MBH 40            // board height (20 visible + 20 buffer)
#define MAXVQ 16          // visible-queue storage
#define MAX_PATH 1024
#define RISK_HORIZON 24
#define MAX_LPR 16        // max leaves collected per tree per round (intra-tree batching)

typedef struct {
    uint16_t board[MBH];
    int active, hold;             // piece-type enums (0=N..7)
    int queue[MAXVQ]; int qlen;
    TetrioRNG rng;                // queue-refill PRNG (mirrors env _tetrio_rng)
    int pending[7]; int pending_pos, pending_len;  // _next_bag remainder
    GarbEntry gq[MAX_GARB_ENTRIES]; int gcnt;
    int b2b, combo;
} MState;

typedef struct {
    int board_height, queue_size, max_holes, garbage_push_delay;
    int auto_push_garbage, auto_fill_queue;
    float c_puct, gamma, w_attack, w_death, return_scale, w_b2b;
    float w_height, w_bumpiness, w_holes;  // board-quality potential weights
    float w_plain;               // cost of a non-difficult clear with nothing queued
    int q_norm;                  // rank on per-tree min-max normalised Q instead of raw units
    int four_wide;               // hold cols 0-2 / 7-9 at FOUR_WIDE_WALL_HEIGHT every step
    float w_residual;            // four_wide: bonus per clearing edge that leaves the middle
                                 // stack top matching a residual template; 0 = off
    int max_len;
    int leaves_per_round;        // L: leaves collected per tree per net round (>=1)
    float vloss;                 // virtual-loss magnitude (scaled-Q units)
    float fpu;                   // unvisited q = node value - fpu; <0 scores 0
    int simulation_budget, risk_gate;
    bool total_attack_credit;
    float row_cost;
    float pc_prior_bonus;
    float risk_threshold;
    int root_halving;
    bool complete_root_t_spins;
} MConfig;

typedef struct {
    float prediction[MCAP][RISK_HORIZON];
    float sum[MCAP][RISK_HORIZON];
    bool breaks[MCAP], immediate_death[MCAP];
    float pc_surplus[MCAP];
} MRisk;

typedef struct MNode {
    MState st;
    bool terminal, expanded;
    bool awaiting_eval;          // expanded this round, priors/value not set yet (collision marker)
    float value, continuation_value;
    int legal[MCAP]; int n_legal;
    int desc[MCAP][5];            // (is_hold, rot, norm_col, landing_row, spin) per legal slot
    float prior[MCAP], N[MCAP], W[MCAP], Q[MCAP], edge_reward[MCAP];
    // Wv accumulates objective returns in attack/risk mode, leaf + death in scalar mode.
    float edge_value[MCAP], Wv[MCAP], virtual_visits[MCAP];
    MRisk* risk;
    struct MNode* child[MCAP];
} MNode;

typedef struct { MNode* node; int slot; } PathEntry;

typedef struct {
    MNode* root;
    bool alive;                  // a live game with a spawnable (enumerable) root
    bool dead;                   // root had no legal placement
    // per-tree bump arena (sized to root + one node per simulation). Pre-allocated
    // single-threaded so node alloc inside the OpenMP region never hits the malloc lock.
    MNode* pool; int pool_used, pool_cap;
    // per-round pending leaves awaiting net eval (intra-tree batching: up to L per round).
    // path[p]/path_len[p] is the descent path of pending[p], kept so apply_leaves can revert
    // its virtual loss and back up the real value.
    PathEntry path[MAX_LPR][MAX_PATH]; int path_len[MAX_LPR];
    MNode* pending[MAX_LPR]; int n_pending;
    // Descents that collided with a pending leaf. Their virtual loss steers the round's
    // later descents elsewhere and is reverted with the pending ones.
    PathEntry cpath[MAX_LPR][MAX_PATH]; int cpath_len[MAX_LPR]; int n_collided;
    float qmin, qmax;            // range of committed Q
    MRisk* risk_pool;
    int completed, max_depth, error;
    uint8_t root_admitted[MCAP];
    int focused[MCAP], focus_count, focus_quota, focus_stage_budget;
    bool focus_ready;
} MTree;

typedef struct {
    int num_trees;
    int max_nodes;
    int n_threads;               // capped OpenMP thread count (see mcts_create)
    int prev_omp_threads;        // process OMP default, restored on destroy
    MConfig cfg;
    MTree* trees;
} MEngine;

// --- node arena (bump allocator; no malloc in the parallel region) ---
static MNode* mtree_alloc(MTree* t) {
    if (t->pool_used >= t->pool_cap) return NULL;  // arena full
    MNode* n = &t->pool[t->pool_used++];
    memset(n, 0, sizeof(MNode));
    if (t->risk_pool) {
        n->risk = &t->risk_pool[t->pool_used - 1];
        memset(n->risk, 0, sizeof(MRisk));
    }
    return n;
}

// --- piece queue (mirror env _fill_queue: pending FIFO then fresh TetrioRNG bag) ---
static int mstate_draw(MState* s) {
    if (s->pending_len <= 0) {
        rng_next_bag(&s->rng, s->pending);
        s->pending_pos = 0; s->pending_len = 7;
    }
    int p = s->pending[s->pending_pos++]; s->pending_len--;
    return p;
}
static int mstate_pop(MState* s) {
    if (s->qlen <= 0) return PIECE_N;
    int p = s->queue[0];
    for (int i = 0; i < s->qlen - 1; i++) s->queue[i] = s->queue[i + 1];
    s->qlen--;
    return p;
}
static void mstate_fill(MState* s, const MConfig* cfg) {
    while (s->qlen < cfg->queue_size) s->queue[s->qlen++] = mstate_draw(s);
}

static int mcts_first_filled(const uint16_t* board, int height) {
    int row = 0;
    while (row < height && !board[row]) row++;
    return row;
}

static bool mcts_exceeds_holes(const uint16_t* board, int height, int limit) {
    if (limit < 0) return false;
    int top = mcts_first_filled(board, height);
    if ((height - top) * BOARD_COLS <= limit) return false;
    // Every enclosed empty cell has at least one occupied cell above it.
    uint16_t covered = 0;
    int upper = 0;
    for (int r = top; r < height; r++) {
        upper += __builtin_popcount(covered & ~board[r]);
        if (upper > limit)
            return count_board_enclosed_cells(board, height, top) > limit;
        covered |= board[r];
    }
    return false;
}

// --- 4-wide walls: filled up to FOUR_WIDE_WALL_HEIGHT, empty above ---
static inline void four_wide_normalize(uint16_t* board, int bh) {
    int top = bh - FOUR_WIDE_WALL_HEIGHT;
    if (top < 0) top = 0;
    for (int r = 0; r < top; r++) board[r] &= (uint16_t)~FOUR_WIDE_WALL_MASK;
    for (int r = top; r < bh; r++) board[r] |= (uint16_t)FOUR_WIDE_WALL_MASK;
}

// --- 4-wide residuals: does the top of the middle stack (cols 3-6) match a template? ---
// A RESIDUAL_ROWS-tall window opens at the topmost occupied middle row; rows at or below
// the floor read as full, so the floor satisfies a template's support row and a template
// that cannot fit is rejected. An empty middle matches nothing.
static int residual_match(const uint16_t* board, int bh) {
    int t = 0;
    while (t < bh && ((board[t] >> 3) & 0xF) == 0) t++;
    if (t == bh) return 0;
    uint32_t win = 0;
    for (int k = 0; k < RESIDUAL_ROWS; k++) {
        int r = t + k;
        uint32_t mid = r < bh ? (uint32_t)((board[r] >> 3) & 0xF) : 0xFu;
        win |= mid << (4 * k);
    }
    for (int i = 0; i < NUM_RESIDUALS; i++) {
        if ((win & RESIDUAL_FILLED[i]) == RESIDUAL_FILLED[i] &&
            (win & RESIDUAL_EMPTY[i]) == 0) return 1;
    }
    return 0;
}

static float mcts_total_attack(float attack, int before, int after, bool dead) {
    int starting_bank = before >= 4 ? before : 0;
    int payable_bank = !dead && after >= 4 ? after : 0;
    return attack + (payable_bank - starting_bank);
}

// One placement: full physical attack/cancellation, objective credit, and death.
static float mcts_apply_step(MState* s, const MConfig* cfg, const int* d, bool* out_terminal,
                             float* out_credit, bool* out_plain, int* out_clears,
                             int* out_pc_rows) {
    int is_hold = d[0], rot = d[1], norm_col = d[2], landing_row = d[3], spin = d[4];
    int played;
    if (is_hold) {
        played = (s->hold == PIECE_N) ? mstate_pop(s) : s->hold;
        s->hold = s->active;
    } else {
        played = s->active;
    }
    int col = norm_col - B2B_PIECES[played].orientations[rot].min_col;
    lock_piece_on_board(s->board, cfg->board_height, played, rot, landing_row, col);
    int clears = clear_lines(s->board, cfg->board_height);
    if (out_clears) *out_clears = clears;
    bool pc = clears && is_perfect_clear(s->board, cfg->board_height, cfg->four_wide);
    if (out_pc_rows) *out_pc_rows = pc ? clears : 0;
    AttackResult ar = compute_attack(clears, spin, s->b2b, s->combo, pc);
    bool recovery = clears > 0 && s->b2b == -1 && s->combo >= 0;
    s->b2b = ar.new_b2b; s->combo = ar.new_combo;
    float attack = ar.attack;
    int pending = garb_total(s->gq, s->gcnt);
    *out_credit = (ar.b2b_maintaining || (cfg->risk_gate && recovery)) ? attack
        : (cfg->risk_gate ? 0.0f : fminf(attack, (float)pending));
    *out_plain = clears > 0 && !ar.b2b_maintaining && pending == 0;
    s->active = mstate_pop(s);

    bool top_out = board_topped_out(s->board, cfg->board_height);

    if (attack > 0) garb_cancel(s->gq, &s->gcnt, (int)attack);
    if (cfg->auto_push_garbage && clears == 0) {
        garb_tick(s->gq, s->gcnt);
        garb_push_one(s->board, cfg->board_height, s->gq, &s->gcnt);
    }
    // _add_to_garbage_queue is a no-op in sims (garbage_chance=0).
    if (cfg->auto_push_garbage && cfg->garbage_push_delay == 0)
        garb_push_all(s->board, cfg->board_height, s->gq, &s->gcnt);

    // Same position as the env's re-level: after garbage, before the garbage top-out
    // check, and before the board is stored and enumerated.
    if (cfg->four_wide) four_wide_normalize(s->board, cfg->board_height);

    bool garbage_top_out = board_topped_out(s->board, cfg->board_height);
    bool exceeded_holes = mcts_exceeds_holes(s->board, cfg->board_height, cfg->max_holes);

    *out_terminal = top_out || exceeded_holes || garbage_top_out;
    if (cfg->auto_fill_queue) mstate_fill(s, cfg);
    return attack;
}

// --- enumerate candidates into node: every unique resting placement per hold/no-hold
//     branch, packed in BFS first-seen order, truncated at MBRANCH; false if dead ---
static bool mcts_enumerate(MNode* node, const MConfig* cfg) {
    static __thread int32_t erot[MENUM_MAX], encol[MENUM_MAX], elr[MENUM_MAX], espin[MENUM_MAX];
    const uint16_t* board = node->st.board;
    int ml = cfg->max_len;
    int n_nh = find_unique_placements_c(board, cfg->board_height, node->st.active,
                                        SPAWN_ROW, 3, 0, ml, 0, MENUM_MAX,
                                        erot, encol, elr, espin, NULL);
    int holdpiece = node->st.hold != PIECE_N ? node->st.hold : node->st.queue[0];
    bool dup_hold = node->st.hold != PIECE_N && node->st.hold == node->st.active;
    // Second call reuses the same TLS buffers after packing no-hold.
    node->n_legal = 0;
    int pack_nh = n_nh < MBRANCH ? n_nh : MBRANCH;
    for (int i = 0; i < pack_nh; i++) {
        int slot = i;
        node->legal[node->n_legal++] = slot;
        node->desc[slot][0] = 0;
        node->desc[slot][1] = erot[i];
        node->desc[slot][2] = encol[i];
        node->desc[slot][3] = elr[i];
        node->desc[slot][4] = espin[i];
    }
    int n_h = dup_hold ? 0
                       : find_unique_placements_c(board, cfg->board_height, holdpiece,
                                                  SPAWN_ROW, 3, 0, ml, 1, MENUM_MAX,
                                                  erot, encol, elr, espin, NULL);
    int pack_h = n_h < MBRANCH ? n_h : MBRANCH;
    for (int i = 0; i < pack_h; i++) {
        int slot = MBRANCH + i;
        node->legal[node->n_legal++] = slot;
        node->desc[slot][0] = 1;
        node->desc[slot][1] = erot[i];
        node->desc[slot][2] = encol[i];
        node->desc[slot][3] = elr[i];
        node->desc[slot][4] = espin[i];
    }
    if (node->risk) {
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            MState post = node->st;
            bool terminal = false, plain = false;
            float credit = 0.0f;
            int pc_rows = 0;
            float attack = mcts_apply_step(&post, cfg, node->desc[slot], &terminal,
                                           &credit, &plain, NULL,
                                           cfg->pc_prior_bonus ? &pc_rows : NULL);
            node->risk->breaks[slot] = node->st.b2b >= 0 && post.b2b == -1;
            node->risk->immediate_death[slot] = terminal;
            if (cfg->pc_prior_bonus) {
                node->risk->pc_surplus[slot] = !terminal && pc_rows
                    ? fmaxf(0.0f, mcts_total_attack(attack, node->st.b2b, post.b2b, false)
                                      - 2.0f * pc_rows)
                    : 0.0f;
            }
        }
    }
    return node->n_legal > 0;
}

static void mcts_complete_root_t_spins(MNode* root, const MConfig* cfg) {
    int swap = root->st.active != PIECE_T;
    int held = root->st.hold != PIECE_N ? root->st.hold : root->st.queue[0];
    if (swap && held != PIECE_T) return;

    bool could_clear = false;
    for (int row = 0; row < cfg->board_height; row++) {
        if (__builtin_popcount(root->st.board[row]) >= 7) {
            could_clear = true;
            break;
        }
    }
    if (!could_clear) return;

    int first = swap * MBRANCH;
    int end = first + MBRANCH;
    int slot = first;
    for (int i = 0; i < root->n_legal; i++) {
        int used = root->legal[i];
        if (used >= first && used < end) slot++;
    }
    if (slot == end) return;

    LockPath paths[SURVIVAL_LOCK_CAPACITY];
    int count = enumerate_bounded_lock_paths_c(
        root->st.board, cfg->board_height, PIECE_T, SPAWN_ROW, 3, swap, false,
        cfg->max_len, SURVIVAL_LOCK_CAPACITY, paths);
    for (int i = 0; i < count && slot < end; i++) {
        const LockPath* path = &paths[i];
        if (path->spin == SPIN_NONE) continue;
        int desc[] = {swap, path->rotation, path->norm_col, path->landing_row, path->spin};
        bool found = false;
        for (int old = first; old < slot; old++) {
            if (memcmp(root->desc[old], desc, sizeof(desc)) == 0) {
                found = true;
                break;
            }
        }
        if (found) continue;

        MState after = root->st;
        bool dead, plain;
        int clears, pc_rows;
        float credit;
        float attack = mcts_apply_step(&after, cfg, desc, &dead, &credit, &plain,
                                       &clears, &pc_rows);
        if (dead || !clears || after.b2b <= root->st.b2b) continue;
        root->risk->breaks[slot] = false;
        root->risk->immediate_death[slot] = false;
        if (cfg->pc_prior_bonus && pc_rows) {
            root->risk->pc_surplus[slot] = fmaxf(0.0f,
                mcts_total_attack(attack, root->st.b2b, after.b2b, false) - 2.0f * pc_rows);
        }
        memcpy(root->desc[slot], desc, sizeof(desc));
        root->legal[root->n_legal++] = slot++;
    }
}

// --- build the net-input request row for a node ---
static void mcts_fill_request(const MNode* node, const MConfig* cfg, float* board_out,
                              int64_t* pieces_out, float* bcg_out, float* pls_out, uint8_t* mask_out) {
    const MState* s = &node->st;
    // Emit only the model-visible slice (bottom NET_ROWS rows) so the net contract stays (24,10,1).
    for (int r = 0; r < NET_ROWS; r++)
        for (int c = 0; c < BOARD_COLS; c++)
            board_out[r * BOARD_COLS + c] =
                (float)((s->board[(cfg->board_height - NET_ROWS) + r] >> c) & 1);
    pieces_out[0] = s->active; pieces_out[1] = s->hold;
    for (int i = 0; i < cfg->queue_size; i++) pieces_out[2 + i] = s->queue[i];
    bcg_out[0] = (float)s->b2b; bcg_out[1] = (float)s->combo;
    bcg_out[2] = (float)garb_total(s->gq, s->gcnt);
    int W = 18;
    for (int j = 0; j < MCAP * W; j++) pls_out[j] = 0.0f;
    for (int j = 0; j < MCAP; j++) mask_out[j] = 0;
    int queue0 = s->qlen > 0 ? s->queue[0] : 0;
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        const int* d = node->desc[slot];
        int is_hold = d[0], rot = d[1], norm_col = d[2], landing = d[3], spin = d[4];
        int piece = is_hold == 0 ? s->active : (s->hold != PIECE_N ? s->hold : queue0);
        float* f = &pls_out[(size_t)slot * W];
        if (piece >= 1 && piece <= 7) f[piece - 1] = 1.0f;
        f[7 + rot] = 1.0f;
        f[11] = norm_col / 9.0f;
        // landing row relative to the visible window (matches training)
        float rn = (landing - (cfg->board_height - NET_ROWS)) / (float)(NET_ROWS - 1);
        f[12] = rn < 0.0f ? 0.0f : (rn > 1.0f ? 1.0f : rn);
        f[13 + spin] = 1.0f;
        f[17] = (float)is_hold;
        mask_out[slot] = 1;
    }
}

// Risk curves describe death within h+1 placements, including the selected action.
static float mcts_model_risk(const MNode* node, int slot, int h) {
    if (node->risk->immediate_death[slot]) return 1.0f;
    return node->risk->prediction[slot][h];
}

// Conditional tree risk ranks explored continuations.
static float mcts_action_risk(const MNode* node, int slot, int h) {
    if (node->risk->immediate_death[slot]) return 1.0f;
    return node->N[slot] > 0.0f
        ? node->risk->sum[slot][h] / node->N[slot]
        : mcts_model_risk(node, slot, h);
}

// Surviving actions compete freely when no preserving action is safe.
static void mcts_admit(const MNode* node, const MConfig* cfg, uint8_t* eligible) {
    memset(eligible, 0, MCAP);
    bool has_survivor = false, safe_keep = false;
    if (cfg->risk_gate) {
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            if (node->risk->immediate_death[slot]) continue;
            has_survivor = true;
            if (!node->risk->breaks[slot]
                && mcts_model_risk(node, slot, RISK_HORIZON - 1)
                    <= cfg->risk_threshold) safe_keep = true;
        }
    }
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        if (!cfg->risk_gate) { eligible[slot] = 1; continue; }
        eligible[slot] = (!has_survivor || !node->risk->immediate_death[slot])
            && (!safe_keep || !node->risk->breaks[slot]);
    }
}

// Final choices prefer B2B preservation among safe or minimum-risk actions.
static void mcts_gate(const MNode* node, const MConfig* cfg, uint8_t* eligible) {
    mcts_admit(node, cfg, eligible);
    if (cfg->risk_gate) {
        float best_admitted = 2.0f;
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            if (eligible[slot]) best_admitted = fminf(best_admitted,
                mcts_action_risk(node, slot, RISK_HORIZON - 1));
        }
        float limit = best_admitted <= cfg->risk_threshold
            ? cfg->risk_threshold : best_admitted + 1e-6f;
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            if (mcts_action_risk(node, slot, RISK_HORIZON - 1) > limit)
                eligible[slot] = 0;
        }
        bool has_keep = false;
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            if (eligible[slot] && !node->risk->breaks[slot]) has_keep = true;
        }
        if (has_keep) {
            for (int k = 0; k < node->n_legal; k++) {
                int slot = node->legal[k];
                if (node->risk->breaks[slot]) eligible[slot] = 0;
            }
        }
    }
}

// Leaf continuation follows the gated policy prior.
static void mcts_leaf_risk(const MNode* node, const MConfig* cfg, float* curve) {
    memset(curve, 0, RISK_HORIZON * sizeof(float));
    if (node->terminal || node->n_legal == 0) {
        for (int h = 0; h < RISK_HORIZON; h++) curve[h] = 1.0f;
        return;
    }
    uint8_t eligible[MCAP];
    mcts_gate(node, cfg, eligible);
    float mass = 0.0f;
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        if (!eligible[slot]) continue;
        float weight = node->prior[slot];
        mass += weight;
        for (int h = 0; h < RISK_HORIZON; h++)
            curve[h] += weight * mcts_action_risk(node, slot, h);
    }
    if (mass > 0.0f)
        for (int h = 0; h < RISK_HORIZON; h++) curve[h] /= mass;
    else {
        int count = 0;
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            if (!eligible[slot]) continue;
            count++;
            for (int h = 0; h < RISK_HORIZON; h++)
                curve[h] += mcts_action_risk(node, slot, h);
        }
        if (count) for (int h = 0; h < RISK_HORIZON; h++) curve[h] /= count;
    }
}

static float mcts_continuation_q(const MNode* node, const MConfig* cfg, int slot) {
    const MNode* child = node->child[slot];
    if (!child) return node->Q[slot];
    float value = child->terminal ? 0.0f : child->continuation_value;
    return node->edge_reward[slot] + cfg->gamma * value;
}

static bool root_preferred(const MNode* root, int a, int b) {
    return root->prior[a] > root->prior[b] ||
        (root->prior[a] == root->prior[b] && a < b);
}

static bool root_value_preferred(const MNode* root, int a, int b) {
    return root->Q[a] > root->Q[b] ||
        (root->Q[a] == root->Q[b] && root_preferred(root, a, b));
}

static bool mcts_start_root_focus(MTree* t, const MConfig* cfg) {
    MNode* root = t->root;
    uint8_t gate[MCAP];
    mcts_gate(root, cfg, gate);
    t->focus_ready = true;
    t->focus_count = 0;
    int limit = cfg->simulation_budget - t->completed;
    if (limit > cfg->root_halving) limit = cfg->root_halving;
    for (int k = 0; k < root->n_legal && limit > 0; k++) {
        int slot = root->legal[k];
        if (!gate[slot] || !t->root_admitted[slot]) continue;
        int dst = t->focus_count;
        if (dst == limit) {
            dst--;
            if (!root_preferred(root, slot, t->focused[dst])) continue;
        } else t->focus_count++;
        while (dst && root_preferred(root, slot, t->focused[dst - 1])) {
            t->focused[dst] = t->focused[dst - 1];
            dst--;
        }
        t->focused[dst] = slot;
    }
    if (!t->focus_count) return false;
    int stages = 1;
    for (int n = t->focus_count; n > 1; n = (n + 1) / 2) stages++;
    t->focus_stage_budget = (cfg->simulation_budget - t->completed) / stages;
    int quota = t->focus_stage_budget / t->focus_count;
    t->focus_quota = 0;
    for (int i = 0; i < t->focus_count; i++) {
        int visits = (int)root->N[t->focused[i]];
        if (visits > t->focus_quota) t->focus_quota = visits;
    }
    t->focus_quota += quota > 0 ? quota : 1;
    return true;
}

static bool mcts_prepare_root_focus(MTree* t, const MConfig* cfg) {
    MNode* root = t->root;
    uint8_t allowed[MCAP];
    mcts_admit(root, cfg, allowed);
    int count = 0;
    for (int i = 0; i < t->focus_count; i++) {
        int slot = t->focused[i];
        if (allowed[slot]) t->focused[count++] = slot;
    }
    t->focus_count = count;
    if (!count) return mcts_start_root_focus(t, cfg);
    if (count == 1) return true;
    for (int i = 0; i < count; i++)
        if (root->N[t->focused[i]] < t->focus_quota) return true;

    uint8_t gate[MCAP];
    mcts_gate(root, cfg, gate);
    for (int i = 1; i < count; i++) {
        int slot = t->focused[i], dst = i;
        while (dst > 0) {
            int prev = t->focused[dst - 1];
            if (gate[slot] < gate[prev] ||
                (gate[slot] == gate[prev] && !root_value_preferred(root, slot, prev))) break;
            t->focused[dst--] = prev;
        }
        t->focused[dst] = slot;
    }
    t->focus_count = (count + 1) / 2;
    int quota = t->focus_stage_budget / t->focus_count;
    t->focus_quota += quota > 0 ? quota : 1;
    return true;
}

static int mcts_focus_select(const MTree* t, const MConfig* cfg) {
    const MNode* root = t->root;
    uint8_t admitted[MCAP];
    mcts_admit(root, cfg, admitted);
    int best = -1;
    float minimum = INFINITY;
    for (int i = 0; i < t->focus_count; i++) {
        int slot = t->focused[i];
        if (!admitted[slot]) continue;
        float visits = root->N[slot] + root->virtual_visits[slot];
        if (t->focus_count > 1 && visits >= t->focus_quota) continue;
        if (best < 0 || visits < minimum ||
            (visits == minimum && root_preferred(root, slot, best))) {
            best = slot;
            minimum = visits;
        }
    }
    return best;
}

static void mcts_root_gate(const MTree* t, const MConfig* cfg, uint8_t* eligible) {
    const MNode* root = t->root;
    mcts_gate(root, cfg, eligible);
    if (!t->focus_ready) return;
    int best = -1;
    for (int i = 0; i < t->focus_count; i++) {
        int slot = t->focused[i];
        if (eligible[slot] && root->N[slot] &&
            (best < 0 || root_value_preferred(root, slot, best))) best = slot;
    }
    if (best < 0)
        for (int i = 0; i < root->n_legal; i++) {
            int slot = root->legal[i];
            if (!eligible[slot] || !t->root_admitted[slot]) continue;
            if (best < 0 || (root->N[slot] > 0 && !root->N[best]) ||
                ((root->N[slot] > 0) == (root->N[best] > 0) &&
                 root_value_preferred(root, slot, best))) best = slot;
        }
    memset(eligible, 0, MCAP);
    if (best >= 0) eligible[best] = 1;
}

// Current continuation values use admitted children weighted by committed visits.
static void mtree_refresh_values(MTree* t, const MConfig* cfg) {
    if (!cfg->risk_gate) return;
    for (int i = t->pool_used - 1; i >= 0; i--) {
        MNode* node = &t->pool[i];
        node->continuation_value = node->terminal ? 0.0f : node->value;
        if (node->terminal || !node->expanded) continue;
        uint8_t eligible[MCAP];
        mcts_admit(node, cfg, eligible);
        float total = 0.0f, sum = 0.0f;
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            const MNode* child = node->child[slot];
            if (!eligible[slot] || node->N[slot] <= 0.0f || !child ||
                (!child->expanded && !child->terminal)) continue;
            total += node->N[slot];
            sum += node->N[slot] * mcts_continuation_q(node, cfg, slot);
        }
        if (total > 0.0f) node->continuation_value = sum / total;
    }
}

// --- PUCT ---
// Exploitation is normalised by empirical tree Q bounds when q_norm is set,
// with continuation Q for attack/risk search and empirical Q for scalar search.
// Unvisited children use learned parent value minus fpu, floored at the tree minimum
// under normalisation; with fpu < 0 they score 0.
static int mcts_select(const MNode* node, const MConfig* cfg, float qmin, float qmax) {
    float total = 0.0f, prior_mass = 0.0f;
    int eligible_count = 0;
    uint8_t eligible[MCAP];
    mcts_admit(node, cfg, eligible);
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        if (eligible[slot]) {
            total += node->N[slot] + node->virtual_visits[slot];
            prior_mass += node->prior[slot];
            eligible_count++;
        }
    }
    float best = -1e30f; int best_slot = node->legal[0];
    float sq = sqrtf(total + 1e-8f);
    bool norm = cfg->q_norm && qmax - qmin > 1e-6f;
    float q_new = 0.0f;
    if (cfg->fpu >= 0.0f) {
        float par = node->value;
        if (norm) par = (par - qmin) / (qmax - qmin);
        q_new = par - cfg->fpu;
        if (norm && q_new < 0.0f) q_new = 0.0f;
    }
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        if (!eligible[slot]) continue;
        float n = node->N[slot];
        float virtual = node->virtual_visits[slot];
        float q = q_new;
        if (n > 0) {
            q = cfg->risk_gate ? mcts_continuation_q(node, cfg, slot) : node->Q[slot];
            if (norm) q = (q - qmin) / (qmax - qmin);
        }
        q -= cfg->vloss * virtual / fmaxf(1.0f, n + virtual);
        float prior = node->prior[slot];
        if (cfg->risk_gate)
            prior = prior_mass > 0 ? prior / prior_mass : 1.0f / eligible_count;
        float u = cfg->c_puct * prior * sq / (1.0f + n + virtual);
        float score = q + u;
        if (score > best) { best = score; best_slot = slot; }
    }
    return best_slot;
}
static void mtree_backup(MTree* t, const MConfig* cfg, const PathEntry* path, int len,
                         float leaf_value) {
    float g = leaf_value;
    float gv = leaf_value;
    float curve[RISK_HORIZON] = {0};
    if (cfg->risk_gate && len) {
        MNode* leaf = path[len - 1].node->child[path[len - 1].slot];
        mcts_leaf_risk(leaf, cfg, curve);
    }
    t->completed++;
    if (len > t->max_depth) t->max_depth = len;
    for (int i = len - 1; i >= 0; i--) {
        MNode* node = path[i].node; int slot = path[i].slot;
        g = node->edge_reward[slot] + cfg->gamma * g;
        gv = node->edge_value[slot] + cfg->gamma * gv;
        if (cfg->risk_gate) {
            bool died = node->risk->immediate_death[slot];
            for (int h = RISK_HORIZON - 1; h >= 0; h--)
                curve[h] = died ? 1.0f : (h ? curve[h - 1] : 0.0f);
            for (int h = 0; h < RISK_HORIZON; h++)
                node->risk->sum[slot][h] += curve[h];
        }
        node->N[slot] += 1.0f;
        node->W[slot] += g;
        node->Wv[slot] += gv;
        node->Q[slot] = node->W[slot] / node->N[slot];
        if (node->Q[slot] < t->qmin) t->qmin = node->Q[slot];
        if (node->Q[slot] > t->qmax) t->qmax = node->Q[slot];
    }
}

// Virtual visits affect selection only; committed N/W/Q stay unchanged.
static void mtree_apply_vloss(const PathEntry* path, int len, float vloss) {
    for (int i = 0; i < len; i++) {
        MNode* node = path[i].node; int slot = path[i].slot;
        node->virtual_visits[slot] += 1.0f;
    }
}
static void mtree_revert_vloss(const PathEntry* path, int len, float vloss) {
    for (int i = 0; i < len; i++) {
        MNode* node = path[i].node; int slot = path[i].slot;
        node->virtual_visits[slot] -= 1.0f;
    }
}

// b2b potential for the w_b2b shaping: Phi = min(max(0, b2b), CAP).
#define B2B_POTENTIAL_CAP 45
static inline float b2b_phi(int b2b) {
    int p = b2b > 0 ? b2b : 0;
    return (float)(p < B2B_POTENTIAL_CAP ? p : B2B_POTENTIAL_CAP);
}

// Board-quality potential: max column height, bumpiness and holes of a board, each as a
// fraction of its maximum and capped at 1. An edge pays penalty(parent) -
// gamma*penalty(child).
#define MCTS_HEIGHT_MAX 24.0f
#define MCTS_BUMPINESS_MAX 48.0f
#define MCTS_HOLES_MAX 16.0f
static float mcts_board_penalty(const MConfig* cfg, const uint16_t* board) {
    float pen = 0.0f;
    if (cfg->w_height != 0.0f || cfg->w_bumpiness != 0.0f) {
        int8_t h[BOARD_COLS];
        compute_col_heights_full(board, cfg->board_height, h);
        int max_h = 0, bump = 0;
        for (int c = 0; c < BOARD_COLS; c++) {
            if (h[c] > max_h) max_h = h[c];
            if (c > 0) bump += abs(h[c] - h[c - 1]);
        }
        float hr = (float)max_h / MCTS_HEIGHT_MAX; if (hr > 1.0f) hr = 1.0f;
        float br = (float)bump / MCTS_BUMPINESS_MAX; if (br > 1.0f) br = 1.0f;
        pen += cfg->w_height * hr + cfg->w_bumpiness * br;
    }
    if (cfg->w_holes != 0.0f) {
        int top = mcts_first_filled(board, cfg->board_height);
        float ho = (float)count_board_enclosed_cells(board, cfg->board_height, top) / MCTS_HOLES_MAX;
        if (ho > 1.0f) ho = 1.0f;
        pen += cfg->w_holes * ho;
    }
    return pen;
}

static float mcts_scale_reward(const MConfig* cfg, float reward) {
    return reward / (cfg->return_scale + 1e-8f);
}

// Collect up to L leaves and their paths; terminal descents back up immediately.
static void mcts_collect_round(MTree* t, const MConfig* cfg) {
    mtree_refresh_values(t, cfg);
    t->n_pending = 0;
    t->n_collided = 0;
    int L = cfg->leaves_per_round;
    if (cfg->simulation_budget >= 0 && L > cfg->simulation_budget - t->completed)
        L = cfg->simulation_budget - t->completed;
    if (t->error) return;
    if (L > 0 && t->focus_ready && !mcts_prepare_root_focus(t, cfg)) {
        t->alive = false;
        return;
    }
    // Every descent that backs up counts as one simulation: a pending leaf (backed up when
    // its evaluation arrives) or a dead end (backed up here). A collision counts for nothing,
    // so it gets a virtual loss and the round keeps going, bounded so an exhausted frontier
    // cannot spin.
    int done = 0;
    for (int attempt = 0; attempt < 4 * L && done < L && t->n_pending < MAX_LPR; attempt++) {
        PathEntry* path = t->path[t->n_pending];   // build into the next pending slot's buffer
        int plen = 0;
        MNode* node = t->root;
        while (1) {
            if (node->terminal || node->n_legal == 0) {  // dead end: real backup of 0 in-place
                mtree_backup(t, cfg, path, plen, 0.0f);
                done++;
                break;
            }
            if (node->awaiting_eval) {                   // collision: another descent owns this leaf
                if (t->n_collided < MAX_LPR) {
                    memcpy(t->cpath[t->n_collided], path, sizeof(PathEntry) * plen);
                    t->cpath_len[t->n_collided] = plen;
                    t->n_collided++;
                    mtree_apply_vloss(path, plen, cfg->vloss);
                }
                break;
            }
            if (plen >= MAX_PATH) { t->error = 2; return; }
            int slot = t->focus_ready && node == t->root
                ? mcts_focus_select(t, cfg) : mcts_select(node, cfg, t->qmin, t->qmax);
            if (slot < 0) return;
            path[plen].node = node; path[plen].slot = slot; plen++;
            MNode* child = node->child[slot];
            if (child == NULL) {
                MNode* leaf = mtree_alloc(t);
                if (leaf == NULL) { t->error = 1; return; }
                leaf->st = node->st;
                bool terminal = false;
                float credit = 0.0f;
                bool plain = false;
                int clears;
                float attack = mcts_apply_step(&leaf->st, cfg, node->desc[slot],
                                               &terminal, &credit, &plain, &clears,
                                               NULL);
                float plain_cost = plain ? cfg->w_plain : 0.0f;
                node->child[slot] = leaf;
                // Death (top-out/holes, or a resulting no-legal position) is the loss signal.
                bool dead = terminal || !mcts_enumerate(leaf, cfg);
                if (cfg->total_attack_credit) {
                    credit = mcts_total_attack(attack, node->st.b2b, leaf->st.b2b, dead)
                             - cfg->row_cost * clears;
                }
                if (dead) {
                    leaf->terminal = true;
                    if (node->risk) node->risk->immediate_death[slot] = true;
                    node->edge_value[slot] = -cfg->w_death / (cfg->return_scale + 1e-8f);
                    // Both potentials read 0 at a terminal: the edge returns
                    // -w_b2b*Phi(parent) and refunds the parent's board penalty.
                    node->edge_reward[slot] =
                        mcts_scale_reward(cfg, cfg->w_attack * credit - plain_cost)
                        + (mcts_board_penalty(cfg, node->st.board)
                           - cfg->w_death
                           - cfg->w_b2b * b2b_phi(node->st.b2b))
                              / (cfg->return_scale + 1e-8f);
                    if (cfg->risk_gate) node->edge_value[slot] = node->edge_reward[slot];
                    mtree_backup(t, cfg, path, plen, 0.0f);
                    done++;
                    break;
                }
                node->edge_value[slot] = 0.0f;
                // Potential-based shaping on the bank and on board quality, plus the
                // four_wide residual bonus on a clearing edge that leaves a matching child
                // (combo >= 0 iff the placement cleared).
                float res_bonus =
                    (cfg->four_wide && cfg->w_residual != 0.0f
                     && leaf->st.combo >= 0
                     && residual_match(leaf->st.board, cfg->board_height))
                        ? cfg->w_residual / (cfg->return_scale + 1e-8f)
                        : 0.0f;
                node->edge_reward[slot] =
                    mcts_scale_reward(cfg, cfg->w_attack * credit - plain_cost)
                    + (cfg->w_b2b
                           * (cfg->gamma * b2b_phi(leaf->st.b2b) - b2b_phi(node->st.b2b))
                       + mcts_board_penalty(cfg, node->st.board)
                       - cfg->gamma * mcts_board_penalty(cfg, leaf->st.board))
                          / (cfg->return_scale + 1e-8f)
                    + res_bonus;
                if (cfg->risk_gate) node->edge_value[slot] = node->edge_reward[slot];
                leaf->awaiting_eval = true;
                t->pending[t->n_pending] = leaf;
                t->path_len[t->n_pending] = plen;
                t->n_pending++;
                done++;
                mtree_apply_vloss(path, plen, cfg->vloss);  // steer the next descent away
                break;
            }
            node = child;
        }
    }
}

static void msoftmax_into_prior(MNode* node, const float* logits) {
    float mx = -1e30f;
    for (int k = 0; k < node->n_legal; k++) {
        float logit = logits[node->legal[k]];
        if (logit > mx) mx = logit;
    }
    float sum = 0.0f;
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        node->prior[slot] = expf(logits[slot] - mx);
        sum += node->prior[slot];
    }
    for (int k = 0; k < node->n_legal; k++) node->prior[node->legal[k]] /= sum;
}

static void mcts_policy_prior(MNode* node, const float* logits, const MConfig* cfg) {
    if (!cfg->pc_prior_bonus || !node->risk) {
        msoftmax_into_prior(node, logits);
        return;
    }
    double adjusted[MCAP], mx = -1e30f;
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        adjusted[k] = logits[slot] + (double)cfg->pc_prior_bonus * node->risk->pc_surplus[slot];
        if (adjusted[k] > mx) mx = adjusted[k];
    }
    float sum = 0.0f;
    for (int k = 0; k < node->n_legal; k++) {
        float e = expf((float)(adjusted[k] - mx));
        node->prior[node->legal[k]] = e;
        sum += e;
    }
    for (int k = 0; k < node->n_legal; k++) node->prior[node->legal[k]] /= sum;
}

// ============================================================
// Exported protocol
// ============================================================

void* mcts_create(int num_trees, int board_height, int queue_size,
                  int max_holes, int garbage_push_delay, int auto_push_garbage, int auto_fill_queue,
                  float c_puct, float gamma, float w_attack, float w_death,
                  float return_scale, int max_len, int max_nodes,
                  int leaves_per_round, float vloss, float w_b2b, int q_norm,
                  float w_height, float w_bumpiness, float fpu, float w_holes,
                  float w_plain, int four_wide, float w_residual) {
    b2b_init_pieces();
    // Prime the pathfinder's init_pieces() single-threaded before any parallel enumerate.
    { uint16_t b[MBH]; memset(b, 0, sizeof(b)); int32_t lr[160]; int64_t sq[160 * 32];
      find_placement_candidates_c(b, board_height, PIECE_I, SPAWN_ROW, 3, 0, max_len, 0, sq, lr); }
    MEngine* e = (MEngine*)calloc(1, sizeof(MEngine));
    e->num_trees = num_trees;
    e->max_nodes = max_nodes;
    // Per-round C work is tiny (one small tree per game), so the search is net-bound.
    // Cap threads low (~quarter of logical cores), <= num_trees, and let OMP_NUM_THREADS
    // lower it further.
    int cap = omp_get_num_procs() / 4; if (cap < 1) cap = 1;
    int envmax = omp_get_max_threads();
    e->n_threads = num_trees;
    if (e->n_threads > cap) e->n_threads = cap;
    if (e->n_threads > envmax) e->n_threads = envmax;
    // Size the pool itself, not just the per-region count.  The process default is saved
    // here and restored in mcts_destroy.
    e->prev_omp_threads = omp_get_max_threads();
    omp_set_num_threads(e->n_threads);
    e->cfg.board_height = board_height; e->cfg.queue_size = queue_size;
    e->cfg.max_holes = max_holes;
    e->cfg.garbage_push_delay = garbage_push_delay;
    e->cfg.auto_push_garbage = auto_push_garbage; e->cfg.auto_fill_queue = auto_fill_queue;
    e->cfg.c_puct = c_puct; e->cfg.gamma = gamma;
    e->cfg.w_attack = w_attack; e->cfg.w_death = w_death;
    e->cfg.return_scale = return_scale; e->cfg.w_b2b = w_b2b;
    e->cfg.q_norm = q_norm;
    e->cfg.w_height = w_height; e->cfg.w_bumpiness = w_bumpiness;
    e->cfg.fpu = fpu;
    e->cfg.w_holes = w_holes; e->cfg.w_plain = w_plain;
    e->cfg.four_wide = four_wide;
    e->cfg.w_residual = w_residual;
    e->cfg.max_len = max_len;
    if (leaves_per_round < 1) leaves_per_round = 1;
    if (leaves_per_round > MAX_LPR) leaves_per_round = MAX_LPR;
    e->cfg.leaves_per_round = leaves_per_round;
    e->cfg.vloss = vloss;
    e->cfg.simulation_budget = -1;
    e->trees = (MTree*)calloc(num_trees, sizeof(MTree));
    for (int i = 0; i < num_trees; i++) {
        e->trees[i].pool = (MNode*)calloc((size_t)max_nodes, sizeof(MNode));
        e->trees[i].pool_cap = max_nodes;
    }
    return e;
}

// Set one tree's root state from a live env snapshot.
void mcts_set_root(void* h, int tree, const uint16_t* board, int active, int hold,
                   const int* queue, int qlen, int b2b, int combo,
                   int64_t rng_t, const int* pending, int pending_len,
                   const int* garb_rows, const int* garb_col, const int* garb_timer, int gcnt) {
    MEngine* e = (MEngine*)h;
    MTree* t = &e->trees[tree];
    t->qmin = 1e30f; t->qmax = -1e30f; t->n_collided = 0;
    t->root = NULL; t->alive = false; t->dead = false;
    t->pool_used = 0; t->n_pending = 0;
    t->completed = t->max_depth = t->error = 0;
    t->focus_ready = false;
    t->focus_count = 0;
    memset(t->root_admitted, 0, sizeof(t->root_admitted));
    MNode* root = mtree_alloc(t);
    MState* s = &root->st;
    memset(s, 0, sizeof(*s));
    for (int r = 0; r < e->cfg.board_height; r++) s->board[r] = board[r];
    s->active = active; s->hold = hold;
    if (qlen > MAXVQ) qlen = MAXVQ;
    s->qlen = qlen; for (int i = 0; i < qlen; i++) s->queue[i] = queue[i];
    s->b2b = b2b; s->combo = combo;
    s->rng.t = rng_t;
    s->pending_len = pending_len; s->pending_pos = 0;
    for (int i = 0; i < pending_len; i++) s->pending[i] = pending[i];
    s->gcnt = gcnt;
    for (int i = 0; i < gcnt; i++) { s->gq[i].rows = garb_rows[i]; s->gq[i].col = garb_col[i]; s->gq[i].timer = garb_timer[i]; }
    t->root = root;
}

// Enumerate all roots (parallel). Emits net-input rows for live roots; dead roots flagged.
// Returns nv (#rows); tree_ids[k] = tree index for row k.
int mcts_collect_roots(void* h, float* boards, int64_t* pieces, float* bcg,
                       float* pls, uint8_t* masks, int* tree_ids) {
    MEngine* e = (MEngine*)h;
    const MConfig* cfg = &e->cfg;
    int pw = 2 + cfg->queue_size;
    #pragma omp parallel for schedule(dynamic) num_threads(e->n_threads)
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (t->root == NULL) { t->dead = true; continue; }
        mcts_enumerate(t->root, cfg);
        if (cfg->complete_root_t_spins) mcts_complete_root_t_spins(t->root, cfg);
        if (!t->root->n_legal) { t->dead = true; t->alive = false; }
        else { t->alive = true; }
    }
    int nv = 0;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        mcts_fill_request(t->root, cfg, &boards[(size_t)nv * NET_ROWS * BOARD_COLS],
                          &pieces[(size_t)nv * pw], &bcg[(size_t)nv * 3],
                          &pls[(size_t)nv * MCAP * 18], &masks[(size_t)nv * MCAP]);
        tree_ids[nv] = i; nv++;
    }
    return nv;
}

// Apply root net eval + injected Dirichlet noise (Python-generated, one row per live tree
// in the same order as collect_roots emitted). dir_noise is [nv * MCAP] (only legal slots used).
void mcts_apply_roots(void* h, const float* logits, const float* values,
                      const float* dir_noise, float dir_eps) {
    MEngine* e = (MEngine*)h;
    int row = 0;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        MNode* root = t->root;
        root->value = values[row];
        root->expanded = true;
        mcts_policy_prior(root, &logits[(size_t)row * MCAP], &e->cfg);
        const float* noise = &dir_noise[(size_t)row * MCAP];
        for (int k = 0; k < root->n_legal; k++) {
            int slot = root->legal[k];
            root->prior[slot] = (1.0f - dir_eps) * root->prior[slot] + dir_eps * noise[slot];
        }
        if (e->cfg.root_halving && !mcts_start_root_focus(t, &e->cfg)) t->alive = false;
        row++;
    }
}

// One simulation round: collect up to L leaves per live tree (parallel), emit leaf net-inputs.
// Emission order is tree-major then pending-within-tree; apply_leaves must consume it identically.
int mcts_collect_leaves(void* h, float* boards, int64_t* pieces, float* bcg,
                        float* pls, uint8_t* masks, int* tree_ids) {
    MEngine* e = (MEngine*)h;
    const MConfig* cfg = &e->cfg;
    int pw = 2 + cfg->queue_size;
    #pragma omp parallel for schedule(dynamic) num_threads(e->n_threads)
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        mcts_collect_round(t, cfg);   // fills t->pending[0..n_pending) (+ their vloss paths)
    }
    int nv = 0;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        for (int p = 0; p < t->n_pending; p++) {
            mcts_fill_request(t->pending[p], cfg, &boards[(size_t)nv * NET_ROWS * BOARD_COLS],
                              &pieces[(size_t)nv * pw], &bcg[(size_t)nv * 3],
                              &pls[(size_t)nv * MCAP * 18], &masks[(size_t)nv * MCAP]);
            tree_ids[nv] = i; nv++;
        }
    }
    return nv;
}

// Apply leaf net eval + backup (rows match collect_leaves' emitted order). For each pending leaf:
// set priors+value, revert its virtual loss, then back up the real bootstrap along its path.
void mcts_apply_leaves(void* h, const float* logits, const float* values) {
    MEngine* e = (MEngine*)h;
    const MConfig* cfg = &e->cfg;
    int row = 0;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        for (int p = 0; p < t->n_pending; p++) {
            MNode* leaf = t->pending[p];
            leaf->value = values[row];
            leaf->expanded = true;
            leaf->awaiting_eval = false;
            mcts_policy_prior(leaf, &logits[(size_t)row * MCAP], cfg);
            float boot = leaf->value;
            mtree_revert_vloss(t->path[p], t->path_len[p], cfg->vloss);
            mtree_backup(t, cfg, t->path[p], t->path_len[p], boot);
            row++;
        }
        for (int c = 0; c < t->n_collided; c++)
            mtree_revert_vloss(t->cpath[c], t->cpath_len[c], cfg->vloss);
        t->n_collided = 0;
        t->n_pending = 0;
    }
}

// Read per-tree root visit counts + descriptors. pi/counts are [num_trees*MCAP];
// root_desc is [num_trees*MCAP*5]; dead[num_trees] (1 if no move); root_value[num_trees]
// is the visit-weighted shaping-free root value (return_scale units).
void mcts_result(void* h, float* pi, float* counts, int* root_desc, int* dead,
                 float* root_value) {
    MEngine* e = (MEngine*)h;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        for (int j = 0; j < MCAP; j++) { pi[(size_t)i * MCAP + j] = 0.0f; counts[(size_t)i * MCAP + j] = 0.0f; }
        for (int j = 0; j < MCAP * 5; j++) root_desc[(size_t)i * MCAP * 5 + j] = -1;
        root_value[i] = 0.0f;
        if (!t->alive || t->root == NULL) { dead[i] = 1; continue; }
        dead[i] = 0;
        MNode* root = t->root;
        uint8_t eligible[MCAP];
        mcts_root_gate(t, &e->cfg, eligible);
        float total = 0.0f, wv = 0.0f, prior_mass = 0.0f;
        int eligible_count = 0;
        for (int k = 0; k < root->n_legal; k++) {
            int slot = root->legal[k];
            if (!eligible[slot]) continue;
            eligible_count++;
            total += root->N[slot];
            wv += root->Wv[slot];
            prior_mass += root->prior[slot];
        }
        if (total > 0.0f) root_value[i] = wv / total;
        for (int k = 0; k < root->n_legal; k++) {
            int slot = root->legal[k];
            counts[(size_t)i * MCAP + slot] = root->N[slot];
            pi[(size_t)i * MCAP + slot] = !eligible[slot] ? 0.0f
                : (total > 0 ? root->N[slot] / total
                   : (prior_mass > 0 ? root->prior[slot] / prior_mass
                      : 1.0f / eligible_count));
            for (int d = 0; d < 5; d++) root_desc[((size_t)i * MCAP + slot) * 5 + d] = root->desc[slot][d];
        }
        if (t->focus_ready && !eligible_count) dead[i] = 1;
    }
}

// Optional attack/risk protocol; scalar clients use the same search engine.
int mcts_protocol_version(void) { return 7; }
int mcts_risk_horizon(void) { return RISK_HORIZON; }

void mcts_set_total_attack_credit(void* h, int enabled) {
    ((MEngine*)h)->cfg.total_attack_credit = enabled != 0;
}

int mcts_set_row_cost(void* h, float row_cost) {
    MConfig* cfg = &((MEngine*)h)->cfg;
    if (!isfinite(row_cost) || row_cost < 0.0f ||
        (row_cost > 0.0f && !cfg->total_attack_credit)) return 0;
    cfg->row_cost = row_cost;
    return 1;
}

int mcts_set_pc_prior_bonus(void* h, float bonus) {
    MConfig* cfg = &((MEngine*)h)->cfg;
    if (!isfinite(bonus) || bonus < 0.0f || (bonus > 0.0f && !cfg->risk_gate)) return 0;
    cfg->pc_prior_bonus = bonus;
    return 1;
}

int mcts_set_complete_root_t_spins(void* h) {
    MConfig* cfg = &((MEngine*)h)->cfg;
    if (!cfg->risk_gate || cfg->four_wide || cfg->max_len != LOCK_MAX_KEYS ||
        cfg->board_height != MBH) return 0;
    cfg->complete_root_t_spins = true;
    return 1;
}

int mcts_set_root_halving(void* h, int width) {
    MConfig* cfg = &((MEngine*)h)->cfg;
    if (width < 2 || width > MCAP || cfg->simulation_budget < 2) return 0;
    cfg->root_halving = width;
    return 1;
}

void mcts_set_root_admission(void* h, int tree, const uint8_t* admitted) {
    MTree* t = &((MEngine*)h)->trees[tree];
    memcpy(t->root_admitted, admitted, sizeof(t->root_admitted));
}

int mcts_configure(void* h, int budget, int risk_gate, float threshold) {
    MEngine* e = (MEngine*)h;
    e->cfg.simulation_budget = budget;
    e->cfg.risk_gate = risk_gate;
    e->cfg.risk_threshold = threshold;
    if (risk_gate) {
        for (int i = 0; i < e->num_trees; i++) {
            e->trees[i].risk_pool = calloc(e->max_nodes, sizeof(MRisk));
            if (!e->trees[i].risk_pool) return 0;
        }
    }
    return 1;
}

void mcts_apply_risks(void* h, const float* risks, int roots) {
    MEngine* e = (MEngine*)h;
    int row = 0;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        int count = roots ? 1 : t->n_pending;
        for (int p = 0; p < count; p++) {
            MNode* node = roots ? t->root : t->pending[p];
            if (node->risk) memcpy(node->risk->prediction,
                risks + (size_t)row * MCAP * RISK_HORIZON,
                sizeof(node->risk->prediction));
            row++;
        }
    }
}

// stats columns: completed, maximum depth, error, minimum Q, maximum Q, alive.
void mcts_progress(void* h, float* stats) {
    MEngine* e = (MEngine*)h;
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        stats[6*i] = t->completed;
        stats[6*i+1] = t->max_depth;
        stats[6*i+2] = t->error;
        stats[6*i+3] = t->qmin;
        stats[6*i+4] = t->qmax;
        stats[6*i+5] = t->alive;
    }
}

void mcts_root_risks(void* h, float* curves, uint8_t* eligible, uint8_t* breaks) {
    MEngine* e = (MEngine*)h;
    memset(curves, 0, (size_t)e->num_trees * MCAP * RISK_HORIZON * sizeof(float));
    memset(eligible, 0, (size_t)e->num_trees * MCAP);
    memset(breaks, 0, (size_t)e->num_trees * MCAP);
    for (int i = 0; i < e->num_trees; i++) {
        MTree* t = &e->trees[i];
        if (!t->alive) continue;
        MNode* root = t->root;
        mcts_root_gate(t, &e->cfg, eligible + (size_t)i * MCAP);
        if (!root->risk) continue;
        for (int k = 0; k < root->n_legal; k++) {
            int slot = root->legal[k];
            breaks[(size_t)i * MCAP + slot] = root->risk->breaks[slot];
            for (int h = 0; h < RISK_HORIZON; h++)
                curves[((size_t)i * MCAP + slot) * RISK_HORIZON + h]
                    = mcts_model_risk(root, slot, h);
        }
    }
}

void mcts_destroy(void* h) {
    MEngine* e = (MEngine*)h;
    if (!e) return;
    omp_set_num_threads(e->prev_omp_threads);
    for (int i = 0; i < e->num_trees; i++) {
        free(e->trees[i].pool);
        free(e->trees[i].risk_pool);
    }
    free(e->trees);
    free(e);
}

// Capacity handshake for Python CMCTS (must match MCTS_CANDIDATE_CAPACITY).
int mcts_candidate_capacity(void) { return MCAP; }
int mcts_branch_capacity(void) { return MBRANCH; }
// Height handshake: the walls the search levels must be the ones the env builds.
int mcts_four_wide_wall_height(void) { return FOUR_WIDE_WALL_HEIGHT; }
// ABI handshake: cmcts refuses a .so whose mcts_create arity differs from its argtypes.
int mcts_create_arity(void) { return 25; }
int mcts_result_arity(void) { return 6; }
// Test hook for the residual matcher.
int mcts_residual_match(const uint16_t* board, int board_height) {
    return residual_match(board, board_height);
}

// --- parity hooks: single-state enumerate / step against the deterministic core. ---
// Enumerate one state; out_desc[MCAP*5] (-1 empty), returns n_legal.
int mcts_debug_enum(const uint16_t* board, int board_height, int active, int hold, int queue0,
                    int max_len, int* out_desc) {
    MConfig cfg; memset(&cfg, 0, sizeof(cfg));
    cfg.board_height = board_height; cfg.max_len = max_len;
    b2b_init_pieces();
    MNode node; memset(&node, 0, sizeof(node));
    for (int r = 0; r < board_height; r++) node.st.board[r] = board[r];
    node.st.active = active; node.st.hold = hold; node.st.queue[0] = queue0; node.st.qlen = 1;
    mcts_enumerate(&node, &cfg);
    for (int j = 0; j < MCAP * 5; j++) out_desc[j] = -1;
    for (int k = 0; k < node.n_legal; k++) {
        int slot = node.legal[k];
        for (int d = 0; d < 5; d++) out_desc[slot * 5 + d] = node.desc[slot][d];
    }
    return node.n_legal;
}

// Apply one step to a serialized state; returns raw attack, writes post-step state out.
float mcts_debug_step(uint16_t* board, int board_height, int max_holes,
                      int garbage_push_delay, int queue_size,
                      int* active, int* hold, int* queue, int* qlen,
                      int64_t* rng_t, int* pending, int* pending_len,
                      int* garb_rows, int* garb_col, int* garb_timer, int* gcnt,
                      int* b2b, int* combo, const int* desc, int* out_terminal) {
    MConfig cfg; memset(&cfg, 0, sizeof(cfg));
    cfg.board_height = board_height; cfg.max_holes = max_holes;
    cfg.garbage_push_delay = garbage_push_delay; cfg.queue_size = queue_size;
    cfg.auto_push_garbage = 1; cfg.auto_fill_queue = 1;
    b2b_init_pieces();
    MState s; memset(&s, 0, sizeof(s));
    for (int r = 0; r < board_height; r++) s.board[r] = board[r];
    s.active = *active; s.hold = *hold; s.qlen = *qlen;
    for (int i = 0; i < *qlen; i++) s.queue[i] = queue[i];
    s.rng.t = *rng_t; s.pending_len = *pending_len; s.pending_pos = 0;
    for (int i = 0; i < *pending_len; i++) s.pending[i] = pending[i];
    s.gcnt = *gcnt;
    for (int i = 0; i < *gcnt; i++) { s.gq[i].rows = garb_rows[i]; s.gq[i].col = garb_col[i]; s.gq[i].timer = garb_timer[i]; }
    s.b2b = *b2b; s.combo = *combo;
    bool term = false;
    float credit = 0.0f;
    bool plain = false;
    float attack = mcts_apply_step(&s, &cfg, desc, &term, &credit, &plain, NULL, NULL);
    for (int r = 0; r < board_height; r++) board[r] = s.board[r];
    *active = s.active; *hold = s.hold; *qlen = s.qlen;
    for (int i = 0; i < s.qlen; i++) queue[i] = s.queue[i];
    *rng_t = s.rng.t; *pending_len = s.pending_len;
    for (int i = 0; i < s.pending_len; i++) pending[i] = s.pending[s.pending_pos + i];
    *gcnt = s.gcnt;
    for (int i = 0; i < s.gcnt; i++) { garb_rows[i] = s.gq[i].rows; garb_col[i] = s.gq[i].col; garb_timer[i] = s.gq[i].timer; }
    *b2b = s.b2b; *combo = s.combo;
    *out_terminal = term ? 1 : 0;
    return attack;
}
