#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>

#include "lock_paths.h"

#define BOARD_ROWS 40
#define VISIBLE_ROWS 20
#define BOARD_COLS 10
#define ROTATIONS 4
#define SPIN_STATES 2

// Spin types (match b2b_search.c / Scorer)
#define SPIN_NONE 0
#define SPIN_T_MINI 1
#define SPIN_T_FULL 2
#define SPIN_ALL_MINI 3

// Dense placement-candidate slots per branch: rot*40 + norm_col*4 + spin_type
#define PLACEMENT_SLOTS 160

// Keys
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

// Max Queue Size
#define QUEUE_CAPACITY 8192 // Generous buffer
#define STATE_SPACE (BOARD_ROWS * BOARD_COLS * ROTATIONS)
#define BASE_POSITIONS 80 // 4 rot * 10 cols * 2 spins
#define MAX_LANDINGS 24  // Max distinct landing rows per base slot

typedef struct {
    uint16_t row_masks[4];
    int min_col;
    int max_col;
    int min_row;
    int max_row;
    int row_offsets[4]; // Offset of each row in the 4x4 grid relative to top-left
    // row_masks shifted to the bounding box origin, 4 bits per row. Equal shape_key means
    // identical cells once anchored: I/S/Z rot r == rot r+2, all four O rotations.
    uint16_t shape_key;
} PieceOrientation;

typedef struct {
    PieceOrientation orientations[4];
} PieceDef;

// State tracking
typedef struct {
    int16_t parent;      // Index of the parent state.
    int8_t last_move;
    int16_t depth;
    int8_t delta_r;
    int8_t delta_row;
    int8_t delta_col;
} StateMeta;

// Globals
static PieceDef PIECES[8];
static bool initialized = false;

// Kicks
// Flattened kick tables: [from_rot][to_rot][kick_index][0=row, 1=col]
// 4 rotations -> 4x4 transitions. Each has 5 kicks (SRS). Each kick is (dr, dc).
static int8_t KICKS[4][4][5][2]; 
static int8_t I_KICKS[4][4][5][2];

// -- Initialization --

void init_pieces() {
    if (initialized) return;

    memset(PIECES, 0, sizeof(PIECES));
    memset(KICKS, 0, sizeof(KICKS));
    memset(I_KICKS, 0, sizeof(I_KICKS));

    // I Piece
    // 0: [[1,0],[1,1],[1,2],[1,3]] -> Row 1: 1111(bin)=15. 
    PIECES[PIECE_I].orientations[0] = (PieceOrientation){ .row_masks={0, 15, 0, 0}, .min_col=0, .max_col=3, .min_row=1, .max_row=1, .row_offsets={0,1,2,3} };
    // 1: [[0,2],[1,2],[2,2],[3,2]] -> Cols at 2. 1<<2=4.
    PIECES[PIECE_I].orientations[1] = (PieceOrientation){ .row_masks={4, 4, 4, 4}, .min_col=2, .max_col=2, .min_row=0, .max_row=3, .row_offsets={0,1,2,3} };
    // 2: [[2,0],[2,1],[2,2],[2,3]] -> Row 2: 15.
    PIECES[PIECE_I].orientations[2] = (PieceOrientation){ .row_masks={0, 0, 15, 0}, .min_col=0, .max_col=3, .min_row=2, .max_row=2, .row_offsets={0,1,2,3} };
    // 3: [[0,1],[1,1],[2,1],[3,1]] -> Cols at 1. 1<<1=2.
    PIECES[PIECE_I].orientations[3] = (PieceOrientation){ .row_masks={2, 2, 2, 2}, .min_col=1, .max_col=1, .min_row=0, .max_row=3, .row_offsets={0,1,2,3} };

    // J Piece
    // 0: [[0,0],[1,0],[1,1],[1,2]] -> R0:1(1), R1:7(111)
    PIECES[PIECE_J].orientations[0] = (PieceOrientation){ .row_masks={1, 7, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    // 1: [[0,1],[0,2],[1,1],[2,1]] -> R0:6(110), R1:2, R2:2
    PIECES[PIECE_J].orientations[1] = (PieceOrientation){ .row_masks={6, 2, 2, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    // 2: [[1,0],[1,1],[1,2],[2,2]] -> R1:7, R2:4(100)
    PIECES[PIECE_J].orientations[2] = (PieceOrientation){ .row_masks={0, 7, 4, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    // 3: [[0,1],[1,1],[2,0],[2,1]] -> R0:2, R1:2, R2:3(011)
    PIECES[PIECE_J].orientations[3] = (PieceOrientation){ .row_masks={2, 2, 3, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // L Piece
    // 0: [[0,2],[1,0],[1,1],[1,2]] -> R0:4(100), R1:7
    PIECES[PIECE_L].orientations[0] = (PieceOrientation){ .row_masks={4, 7, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    // 1: [[0,1],[1,1],[2,1],[2,2]] -> R0:2, R1:2, R2:6(110)
    PIECES[PIECE_L].orientations[1] = (PieceOrientation){ .row_masks={2, 2, 6, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    // 2: [[1,0],[1,1],[1,2],[2,0]] -> R1:7, R2:1
    PIECES[PIECE_L].orientations[2] = (PieceOrientation){ .row_masks={0, 7, 1, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    // 3: [[0,0],[0,1],[1,1],[2,1]] -> R0:3, R1:2, R2:2
    PIECES[PIECE_L].orientations[3] = (PieceOrientation){ .row_masks={3, 2, 2, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // O Piece
    // 0: [[0,1],[0,2],[1,1],[1,2]] -> R0:6, R1:6
    // All rotations same
    PieceOrientation o_orient = (PieceOrientation){ .row_masks={6, 6, 0, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    for(int i=0; i<4; i++) PIECES[PIECE_O].orientations[i] = o_orient;

    // S Piece
    // 0: [[0,1],[0,2],[1,0],[1,1]] -> R0:6, R1:3
    PIECES[PIECE_S].orientations[0] = (PieceOrientation){ .row_masks={6, 3, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    // 1: [[0,1],[1,1],[1,2],[2,2]] -> R0:2, R1:6, R2:4
    PIECES[PIECE_S].orientations[1] = (PieceOrientation){ .row_masks={2, 6, 4, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    // 2: [[1,1],[1,2],[2,0],[2,1]] -> R1:6, R2:3
    PIECES[PIECE_S].orientations[2] = (PieceOrientation){ .row_masks={0, 6, 3, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    // 3: [[0,0],[1,0],[1,1],[2,1]] -> R0:1, R1:3, R2:2
    PIECES[PIECE_S].orientations[3] = (PieceOrientation){ .row_masks={1, 3, 2, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // T Piece
    // 0: [[0,1],[1,0],[1,1],[1,2]] -> R0:2, R1:7
    PIECES[PIECE_T].orientations[0] = (PieceOrientation){ .row_masks={2, 7, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    // 1: [[0,1],[1,1],[1,2],[2,1]] -> R0:2, R1:6, R2:2
    PIECES[PIECE_T].orientations[1] = (PieceOrientation){ .row_masks={2, 6, 2, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    // 2: [[1,0],[1,1],[1,2],[2,1]] -> R1:7, R2:2
    PIECES[PIECE_T].orientations[2] = (PieceOrientation){ .row_masks={0, 7, 2, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    // 3: [[0,1],[1,0],[1,1],[2,1]] -> R0:2, R1:3, R2:2
    PIECES[PIECE_T].orientations[3] = (PieceOrientation){ .row_masks={2, 3, 2, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // Z Piece
    // 0: [[0,0],[0,1],[1,1],[1,2]] -> R0:3, R1:6
    PIECES[PIECE_Z].orientations[0] = (PieceOrientation){ .row_masks={3, 6, 0, 0}, .min_col=0, .max_col=2, .min_row=0, .max_row=1, .row_offsets={0,1,2,3} };
    // 1: [[0,2],[1,1],[1,2],[2,1]] -> R0:4, R1:6, R2:2
    PIECES[PIECE_Z].orientations[1] = (PieceOrientation){ .row_masks={4, 6, 2, 0}, .min_col=1, .max_col=2, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };
    // 2: [[1,0],[1,1],[2,1],[2,2]] -> R1:3, R2:6
    PIECES[PIECE_Z].orientations[2] = (PieceOrientation){ .row_masks={0, 3, 6, 0}, .min_col=0, .max_col=2, .min_row=1, .max_row=2, .row_offsets={0,1,2,3} };
    // 3: [[0,1],[1,0],[1,1],[2,0]] -> R0:2, R1:3, R2:1
    PIECES[PIECE_Z].orientations[3] = (PieceOrientation){ .row_masks={2, 3, 1, 0}, .min_col=0, .max_col=1, .min_row=0, .max_row=2, .row_offsets={0,1,2,3} };

    // --- Kicks ---
    // Standard Kicks (J, L, S, T, Z)
    // Offsets are (row, col). The identity (0,0) test is absent from these tables: the
    // unkicked rotation is checked before the kick list.
    
    // Copying values from RotationSystem.py exactly.
    // (0, 1) -> 0->R
    int8_t k01[4][2] = {{0,-1}, {-1,-1}, {2,0}, {2,-1}};
    for(int i=0; i<4; i++) { KICKS[0][1][i][0] = k01[i][0]; KICKS[0][1][i][1] = k01[i][1]; }
    
    // (0, 3) -> 0->L
    int8_t k03[4][2] = {{0,1}, {-1,1}, {2,0}, {2,1}};
    for(int i=0; i<4; i++) { KICKS[0][3][i][0] = k03[i][0]; KICKS[0][3][i][1] = k03[i][1]; }
    
    // (1, 0) -> R->0
    int8_t k10[4][2] = {{0,1}, {1,1}, {-2,0}, {-2,1}};
    for(int i=0; i<4; i++) { KICKS[1][0][i][0] = k10[i][0]; KICKS[1][0][i][1] = k10[i][1]; }

    // (1, 2) -> R->2
    int8_t k12[4][2] = {{0,1}, {1,1}, {-2,0}, {-2,1}};
    for(int i=0; i<4; i++) { KICKS[1][2][i][0] = k12[i][0]; KICKS[1][2][i][1] = k12[i][1]; }
    
    // (2, 1) -> 2->R
    int8_t k21[4][2] = {{0,-1}, {-1,-1}, {2,0}, {2,-1}};
    for(int i=0; i<4; i++) { KICKS[2][1][i][0] = k21[i][0]; KICKS[2][1][i][1] = k21[i][1]; }

    // (2, 3) -> 2->L
    int8_t k23[4][2] = {{0,1}, {-1,1}, {2,0}, {2,1}};
    for(int i=0; i<4; i++) { KICKS[2][3][i][0] = k23[i][0]; KICKS[2][3][i][1] = k23[i][1]; }

    // (3, 0) -> L->0
    int8_t k30[4][2] = {{0,-1}, {1,-1}, {-2,0}, {-2,-1}};
    for(int i=0; i<4; i++) { KICKS[3][0][i][0] = k30[i][0]; KICKS[3][0][i][1] = k30[i][1]; }

    // (3, 2) -> L->2
    int8_t k32[4][2] = {{0,-1}, {1,-1}, {-2,0}, {-2,-1}};
    for(int i=0; i<4; i++) { KICKS[3][2][i][0] = k32[i][0]; KICKS[3][2][i][1] = k32[i][1]; }

    // 180 Kicks (Standard)
    // (0, 2)
    int8_t k02[5][2] = {{-1,0}, {-1,1}, {-1,-1}, {0,1}, {0,-1}};
    for(int i=0; i<5; i++) { KICKS[0][2][i][0] = k02[i][0]; KICKS[0][2][i][1] = k02[i][1]; }
    
    // (1, 3)
    int8_t k13[5][2] = {{0,1}, {-2,1}, {-1,1}, {-2,0}, {-1,0}};
    for(int i=0; i<5; i++) { KICKS[1][3][i][0] = k13[i][0]; KICKS[1][3][i][1] = k13[i][1]; }

    // (2, 0)
    int8_t k20[5][2] = {{1,0}, {1,-1}, {1,1}, {0,-1}, {0,1}};
    for(int i=0; i<5; i++) { KICKS[2][0][i][0] = k20[i][0]; KICKS[2][0][i][1] = k20[i][1]; }

    // (3, 1)
    int8_t k31[5][2] = {{0,-1}, {-2,-1}, {-1,-1}, {-2,0}, {-1,0}};
    for(int i=0; i<5; i++) { KICKS[3][1][i][0] = k31[i][0]; KICKS[3][1][i][1] = k31[i][1]; }

    // I Kicks
    // (0, 1)
    int8_t ik01[4][2] = {{0,1}, {0,-2}, {1,-2}, {-2,1}};
    for(int i=0; i<4; i++) { I_KICKS[0][1][i][0] = ik01[i][0]; I_KICKS[0][1][i][1] = ik01[i][1]; }
    
    // (0, 3)
    int8_t ik03[4][2] = {{0,-1}, {0,2}, {1,2}, {-2,-1}};
    for(int i=0; i<4; i++) { I_KICKS[0][3][i][0] = ik03[i][0]; I_KICKS[0][3][i][1] = ik03[i][1]; }
    
    // (1, 0)
    int8_t ik10[4][2] = {{0,-1}, {0,2}, {2,-1}, {-1,2}};
    for(int i=0; i<4; i++) { I_KICKS[1][0][i][0] = ik10[i][0]; I_KICKS[1][0][i][1] = ik10[i][1]; }
    
    // (1, 2)
    int8_t ik12[4][2] = {{0,-1}, {0,2}, {-2,-1}, {1,2}};
    for(int i=0; i<4; i++) { I_KICKS[1][2][i][0] = ik12[i][0]; I_KICKS[1][2][i][1] = ik12[i][1]; }
    
    // (2, 1)
    int8_t ik21[4][2] = {{0,-2}, {0,1}, {-1,-2}, {2,1}};
    for(int i=0; i<4; i++) { I_KICKS[2][1][i][0] = ik21[i][0]; I_KICKS[2][1][i][1] = ik21[i][1]; }
    
    // (2, 3)
    int8_t ik23[4][2] = {{0,2}, {0,-1}, {-1,2}, {2,-1}};
    for(int i=0; i<4; i++) { I_KICKS[2][3][i][0] = ik23[i][0]; I_KICKS[2][3][i][1] = ik23[i][1]; }
    
    // (3, 0)
    int8_t ik30[4][2] = {{0,1}, {0,-2}, {2,1}, {-1,-2}};
    for(int i=0; i<4; i++) { I_KICKS[3][0][i][0] = ik30[i][0]; I_KICKS[3][0][i][1] = ik30[i][1]; }
    
    // (3, 2)
    int8_t ik32[4][2] = {{0,1}, {0,-2}, {-2,1}, {1,-2}};
    for(int i=0; i<4; i++) { I_KICKS[3][2][i][0] = ik32[i][0]; I_KICKS[3][2][i][1] = ik32[i][1]; }

    // 180 I Kicks
    // (0, 2)
    int8_t ik02[5][2] = {{-1,0}, {-1,1}, {-1,-1}, {0,1}, {0,-1}};
    for(int i=0; i<5; i++) { I_KICKS[0][2][i][0] = ik02[i][0]; I_KICKS[0][2][i][1] = ik02[i][1]; }

    // (1, 3)
    int8_t ik13[5][2] = {{0,1}, {-2,1}, {-1,1}, {-2,0}, {-1,0}};
    for(int i=0; i<5; i++) { I_KICKS[1][3][i][0] = ik13[i][0]; I_KICKS[1][3][i][1] = ik13[i][1]; }

    // (2, 0)
    int8_t ik20[5][2] = {{1,0}, {1,-1}, {1,1}, {0,-1}, {0,1}};
    for(int i=0; i<5; i++) { I_KICKS[2][0][i][0] = ik20[i][0]; I_KICKS[2][0][i][1] = ik20[i][1]; }

    // (3, 1)
    int8_t ik31[5][2] = {{0,-1}, {-2,-1}, {-1,-1}, {-2,0}, {-1,0}};
    for(int i=0; i<5; i++) { I_KICKS[3][1][i][0] = ik31[i][0]; I_KICKS[3][1][i][1] = ik31[i][1]; }

    // shape_key: row_masks shifted to the bounding box origin, packed 4 bits per row.
    for (int p = 0; p < 8; p++) {
        for (int r = 0; r < 4; r++) {
            PieceOrientation* o = &PIECES[p].orientations[r];
            uint16_t k = 0;
            for (int j = 0; j + o->min_row <= o->max_row && j < 4; j++) {
                k |= (uint16_t)(((o->row_masks[o->min_row + j] >> o->min_col) & 0xF) << (4 * j));
            }
            o->shape_key = k;
        }
    }

    initialized = true;
}

// -- Helpers --

int check_collision(const uint16_t* board_rows, int board_height, int piece_type, int rot, int r, int c) {
    PieceOrientation* ori = &PIECES[piece_type].orientations[rot];
    
    // Bounds: disallow negative rows (matches Python overlaps/_can_occupy) and right/left walls.
    if (c + ori->min_col < 0 || c + ori->max_col >= BOARD_COLS) return 1;
    if (r + ori->min_row < 0) return 1;
    if (r + ori->max_row >= board_height) return 1;

    for (int i = 0; i < 4; i++) {
        int board_row = r + i;
        if (board_row < 0 || board_row >= board_height) continue;
        
        uint16_t mask = ori->row_masks[i];
        uint16_t shifted;
        if (c >= 0) {
            shifted = mask << c;
        } else {
            shifted = mask >> (-c);
        }
        
        if (board_rows[board_row] & shifted) return 1;
    }
    return 0;
}

int hard_drop_row(const uint16_t* board_rows, int board_height, int piece_type, int rot, int r, int c) {
    int curr = r;
    while (!check_collision(board_rows, board_height, piece_type, rot, curr + 1, c)) {
        curr++;
    }
    return curr;
}

// Encode state: (row * 10 + norm_col) * 4 + rot
// norm_col = col + min_col
// This ensures we index by [0..cols)
int encode_state(int r, int c, int rot, int piece_type) {
    int min_col = PIECES[piece_type].orientations[rot].min_col;
    int norm_col = c + min_col;
    if (norm_col < 0 || norm_col >= BOARD_COLS) return -1;
    if (r < 0 || r >= BOARD_ROWS) return -1;
    
    return ((r * BOARD_COLS) + norm_col) * 4 + rot;
}

void decode_state(int state, int* r, int* c, int* rot, int piece_type) {
    *rot = state % 4;
    int base = state / 4;
    int norm_col = base % BOARD_COLS;
    *r = base / BOARD_COLS;
    
    int min_col = PIECES[piece_type].orientations[*rot].min_col;
    *c = norm_col - min_col;
}

// Detailed T-spin type: SPIN_NONE / SPIN_T_MINI / SPIN_T_FULL (matches b2b_search.c).
static int detect_t_spin(const uint16_t* board, int board_height, int r, int c, int rot, int delta_loc_sum) {
    // 3-corner rule + front/back split
    // T Piece corners: (0,0), (0,2), (2,0), (2,2)
    // Board bounds check included
    
    // Front corners depend on rotation.
    // "Front" means the side the T is pointing to.
    // T points: 0=Up, 1=Right, 2=Down, 3=Left.
    // 0: Pointing Up (row 0, col 1). Front corners are (0,0) and (0,2). Back are (2,0), (2,2).
    // 1: Pointing Right (row 1, col 2). Front: (0,2), (2,2).
    // 2: Pointing Down (row 2, col 1). Front: (2,0), (2,2).
    // 3: Pointing Left (row 1, col 0). Front: (0,0), (2,0).
    
    int corners_filled = 0;
    int front_corners_filled = 0;
    
    int corners[4][2] = {{0,0}, {0,2}, {2,2}, {2,0}}; // TL, TR, BR, BL
    
    for (int i=0; i<4; i++) {
        int cr = r + corners[i][0];
        int cc = c + corners[i][1];
        
        bool filled = false;
        if (cr >= board_height || cc < 0 || cc >= BOARD_COLS) {
            filled = true; // Wall/Floor counts as filled
        } else if (cr < 0) {
            filled = true; // Ceiling counts as filled (matches Scorer.py logic)
        } else {
            if (board[cr] & (1 << cc)) filled = true;
            // Collision logic: 1<<c. So bit 0 is col 0.
        }
        
        if (filled) {
            corners_filled++;
            // Check if it's a front corner
            if ((rot == 0 && (i==0 || i==1)) ||
                (rot == 1 && (i==1 || i==2)) ||
                (rot == 2 && (i==2 || i==3)) ||
                (rot == 3 && (i==3 || i==0))) {
                front_corners_filled++;
            }
        }
    }
    
    if (corners_filled < 3) return SPIN_NONE;
    int back_corners_filled = corners_filled - front_corners_filled;
    if (front_corners_filled == 2 && back_corners_filled >= 1) return SPIN_T_FULL;
    if (front_corners_filled == 1 && back_corners_filled == 2)
        return (delta_loc_sum > 2) ? SPIN_T_FULL : SPIN_T_MINI;
    return SPIN_NONE;
}

bool check_immobility(const uint16_t* board, int board_height, int piece_type, int rot, int r, int c) {
     // Check Left, Right, Up, Down (approx for mobility)
     // Python: `for direction in [(1, 0), (-1, 0), (0, 1), (0, -1)]: if not overlaps...`
     // If ANY move is possible, NO_SPIN (unless T).
     
     int dirs[4][2] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
     for(int i=0; i<4; i++) {
         if (!check_collision(board, board_height, piece_type, rot, r + dirs[i][0], c + dirs[i][1])) {
             return false;
         }
     }
     return true;
}

// 4-value spin type for a resting lock, matching datagen (b2b_search) encoding.
static int compute_spin_type(const uint16_t* board, int board_height, int piece_type,
                             int rot, int land_r, int c, int delta_r, int delta_loc_sum) {
    if (delta_r == 0) return SPIN_NONE;
    if (piece_type == PIECE_T)
        return detect_t_spin(board, board_height, land_r, c, rot, delta_loc_sum);
    return check_immobility(board, board_height, piece_type, rot, land_r, c)
               ? SPIN_ALL_MINI : SPIN_NONE;
}

// -- Candidate collection for row tiers --

typedef struct {
    int count;
    int landing_rows[MAX_LANDINGS];
    int bfs_states[MAX_LANDINGS];
} SlotCandidates;

static void write_sequence(
    const StateMeta* meta, int bfs_state, int is_hold,
    int max_len, int64_t* out_row
) {
    int len = 0;
    int path[STATE_SPACE];
    int curr = bfs_state;

    while(meta[curr].parent != -1) {
        path[len++] = meta[curr].last_move;
        curr = meta[curr].parent;
    }

    // Drop a trailing soft-drop: the appended hard-drop re-descends to the same row.
    int start = (len > 0 && path[0] == KEY_SOFT_DROP) ? 1 : 0;

    int p = 0;
    out_row[p++] = KEY_START;
    if (is_hold) out_row[p++] = KEY_HOLD;

    for(int i=len-1; i>=start; i--) {
        if (p < max_len) out_row[p++] = path[i];
    }

    if (p < max_len) out_row[p++] = KEY_HARD_DROP;
    while(p < max_len) out_row[p++] = KEY_PAD;
}

static void sort_candidates(SlotCandidates* slot) {
    int n = slot->count;
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (slot->landing_rows[j] < slot->landing_rows[i]) {
                int tmp_r = slot->landing_rows[i];
                slot->landing_rows[i] = slot->landing_rows[j];
                slot->landing_rows[j] = tmp_r;
                int tmp_s = slot->bfs_states[i];
                slot->bfs_states[i] = slot->bfs_states[j];
                slot->bfs_states[j] = tmp_s;
            }
        }
    }
}

static bool is_rotation_key(int key) {
    return key >= KEY_CLOCKWISE && key <= KEY_ROTATE_180;
}

static int key_destination(const uint16_t* board, int height, int piece,
                           int key, int* row, int* col, int* rot) {
    if (key == KEY_SOFT_DROP) {
        *row = hard_drop_row(board, height, piece, *rot, *row, *col);
        return 0;
    }
    if (!is_rotation_key(key)) {
        int direction = (key == KEY_TAP_LEFT || key == KEY_DAS_LEFT) ? -1 : 1;
        int steps = key <= KEY_TAP_RIGHT ? 1 : BOARD_COLS;
        while (steps-- && !check_collision(board, height, piece, *rot, *row,
                                           *col + direction)) {
            *col += direction;
        }
        return 0;
    }

    int delta = key == KEY_CLOCKWISE ? 1 : (key == KEY_ANTICLOCKWISE ? -1 : 2);
    int next_rot = (*rot + delta + ROTATIONS) % ROTATIONS;
    if (!check_collision(board, height, piece, next_rot, *row, *col)) {
        *rot = next_rot;
        return delta;
    }

    const int8_t (*table)[2] = piece == PIECE_I ? I_KICKS[*rot][next_rot]
                                             : KICKS[*rot][next_rot];
    int count = key == KEY_ROTATE_180 ? 5 : 4;
    for (int i = 0; i < count; i++) {
        int next_row = *row + table[i][0];
        int next_col = *col + table[i][1];
        if (!check_collision(board, height, piece, next_rot, next_row, next_col)) {
            *row = next_row;
            *col = next_col;
            *rot = next_rot;
            return delta;
        }
    }
    return 0;
}

// Enter below the center and prove one repeatable circuit in the lock buffer.
bool washing_lock_c(const uint16_t* board, int piece, int start_row, bool hold,
                    int y, int x, LockPath* out) {
    if (piece != PIECE_L && piece != PIECE_J) return false;
    init_pieces();
    int d = piece == PIECE_L ? 1 : -1;
    int turn = d == 1 ? KEY_CLOCKWISE : KEY_ANTICLOCKWISE;
    int side = d == 1 ? KEY_ANTICLOCKWISE : KEY_CLOCKWISE;
    int pivot = x + d;
    int8_t keys[LOCK_MAX_KEYS];
    int n = 0;
    if (hold) keys[n++] = KEY_HOLD;
    if (pivot == 0 || pivot == BOARD_COLS - 1) {
        keys[n++] = side;
        keys[n++] = pivot == 0 ? KEY_DAS_LEFT : KEY_DAS_RIGHT;
    } else {
        if (pivot == 1) keys[n++] = KEY_DAS_LEFT;
        else if (pivot >= 7) {
            keys[n++] = KEY_DAS_RIGHT;
            if (pivot == 7) keys[n++] = KEY_TAP_LEFT;
        } else {
            for (int i = 0; i < abs(pivot - 4); i++)
                keys[n++] = pivot < 4 ? KEY_TAP_LEFT : KEY_TAP_RIGHT;
        }
        keys[n++] = side;
    }
    keys[n++] = KEY_SOFT_DROP;
    int row = start_row, col = 3, rot = 0;
    if (check_collision(board, BOARD_ROWS, piece, rot, row, col)) return false;
    for (int i = hold; i < n; i++)
        key_destination(board, BOARD_ROWS, piece, keys[i], &row, &col, &rot);

    const int dy[] = {0, 1, 0, -1}, dx[] = {d, 0, -d, 0};
    for (int i = 0; i <= 5; i++) {
        int phase = i % 4;
        if (row + 1 != y + dy[phase] || col + 1 != x + dx[phase] ||
            rot != ((phase - 1) * d + 4) % 4) return false;
        if (i == 5) break;
        phase = (phase + 1) % 4;
        keys[n++] = turn;
        if (!key_destination(board, BOARD_ROWS, piece, turn, &row, &col, &rot))
            return false;
        if (phase == 3 || phase == 0) {
            if (row + 1 != y + dy[phase] - 1 || col + 1 != x + dx[phase])
                return false;
            keys[n++] = KEY_SOFT_DROP;
            row = hard_drop_row(board, BOARD_ROWS, piece, rot, row, col);
        }
    }
    if (hard_drop_row(board, BOARD_ROWS, piece, rot, row, col) != row)
        return false;
    int spin = compute_spin_type(board, BOARD_ROWS, piece, rot, row, col, d, 2);
    keys[n++] = KEY_HARD_DROP;
    *out = (LockPath){rot, col, row, spin, n, {0}};
    memcpy(out->keys, keys, n);
    return true;
}

static void bfs_expand(const uint16_t* board_rows, int board_height, int piece_type,
                       int curr_state, int r, int c, int rot, int depth, bool only_drop,
                       StateMeta* meta, bool* visited, int* queue, int* tail) {
    int first_key = only_drop ? KEY_SOFT_DROP : KEY_TAP_LEFT;
    for (int key = first_key; key <= KEY_SOFT_DROP; key++) {
        int nr = r, nc = c, nrot = rot;
        int dr = key_destination(board_rows, board_height, piece_type, key,
                                 &nr, &nc, &nrot);
        if (nr == r && nc == c && nrot == rot) continue;

        int next_s = encode_state(nr, nc, nrot, piece_type);
        if (next_s == -1 || visited[next_s]) continue;

        visited[next_s] = true;
        meta[next_s].parent = curr_state;
        meta[next_s].last_move = key;
        meta[next_s].depth = depth + 1;
        meta[next_s].delta_r = dr;
        meta[next_s].delta_row = nr - r;
        meta[next_s].delta_col = nc - c;

        queue[(*tail)++] = next_s;
        *tail %= QUEUE_CAPACITY;
    }
}

// -- Main BFS --

void find_sequences_c(
    const uint16_t* board_rows,
    const int board_height,
    const int piece_type,
    const int start_row,
    const int start_col,
    const int start_rot,
    const int max_len,
    const int is_hold,
    const int num_row_tiers,
    int64_t* output_buffer // Array of size [80 * num_row_tiers * max_len]
) {
    if (!initialized) init_pieces();

    // START, optional HOLD, and HARD_DROP always occupy slots. A final soft drop can be
    // explored one step past this budget because write_sequence replaces it with HARD_DROP.
    int max_depth = max_len - 2 - (is_hold != 0);
    if (max_depth < 0) return;

    static StateMeta meta[STATE_SPACE];
    static bool visited[STATE_SPACE];
    static int queue[QUEUE_CAPACITY];
    static SlotCandidates candidates[BASE_POSITIONS];

    for(int i=0; i<STATE_SPACE; i++) {
        visited[i] = false;
        meta[i].parent = -1;
    }
    for(int i=0; i<BASE_POSITIONS; i++) {
        candidates[i].count = 0;
    }
    
    int start_state = encode_state(start_row, start_col, start_rot, piece_type);
    if (start_state == -1 || check_collision(board_rows, board_height, piece_type, start_rot, start_row, start_col)) {
        return;
    }
    
    int head = 0;
    int tail = 0;
    
    queue[tail++] = start_state;
    visited[start_state] = true;
    meta[start_state] = (StateMeta){.parent = -1, .last_move = KEY_START};
    
    int visible_start = board_height - VISIBLE_ROWS;
    
    while(head != tail) {
        int curr_state = queue[head++];
        head %= QUEUE_CAPACITY;
        
        int r, c, rot;
        decode_state(curr_state, &r, &c, &rot, piece_type);
        int depth = meta[curr_state].depth;
        
        int land_r = hard_drop_row(board_rows, board_height, piece_type, rot, r, c);

        if (r == land_r && land_r >= visible_start && land_r < visible_start + VISIBLE_ROWS) {
            int delta_sum = abs(meta[curr_state].delta_row) + abs(meta[curr_state].delta_col);
            bool is_spin = compute_spin_type(board_rows, board_height, piece_type, rot, land_r,
                                             c, meta[curr_state].delta_r, delta_sum) != SPIN_NONE;

            int norm_col = c + PIECES[piece_type].orientations[rot].min_col;
            int base_idx = rot * BOARD_COLS * SPIN_STATES + norm_col * SPIN_STATES + (is_spin ? 1 : 0);
            
            SlotCandidates* slot = &candidates[base_idx];
            bool dup = false;
            for (int i = 0; i < slot->count; i++) {
                if (slot->landing_rows[i] == land_r) { dup = true; break; }
            }
            if (!dup && slot->count < MAX_LANDINGS) {
                slot->landing_rows[slot->count] = land_r;
                slot->bfs_states[slot->count] = curr_state;
                slot->count++;
            }
        }
        
        if (depth > max_depth) continue;

        bfs_expand(board_rows, board_height, piece_type, curr_state, r, c, rot, depth,
                   depth == max_depth, meta, visited, queue, &tail);
    }

    // Post-process: select tier representatives and write sequences
    int N = num_row_tiers;
    for (int base = 0; base < BASE_POSITIONS; base++) {
        SlotCandidates* slot = &candidates[base];
        int K = slot->count;
        if (K == 0) continue;

        sort_candidates(slot);

        int selected_indices[MAX_LANDINGS];
        int num_selected;

        if (K <= N) {
            num_selected = K;
            for (int i = 0; i < K; i++) selected_indices[i] = i;
        } else {
            num_selected = N;
            for (int t = 0; t < N; t++) {
                if (N == 1) {
                    selected_indices[t] = 0;
                } else {
                    selected_indices[t] = (int)(0.5 + (double)t * (double)(K - 1) / (double)(N - 1));
                }
            }
        }

        for (int t = 0; t < num_selected; t++) {
            int ci = selected_indices[t];
            int out_slot = base * N + t;
            write_sequence(meta, slot->bfs_states[ci], is_hold,
                           max_len, &output_buffer[out_slot * max_len]);
        }
    }
}

// Dense placement-candidate enumeration for the candidate-ranking net: every reachable
// resting placement, keyed by rot*40 + norm_col*4 + spin_type (one slot; deepest landing row
// kept on collision). No death-pruning, so a playable board never yields an empty set.
// Encoding matches datagen (b2b_search).
void find_placement_candidates_c(
    const uint16_t* board_rows,
    const int board_height,
    const int piece_type,
    const int start_row,
    const int start_col,
    const int start_rot,
    const int max_len,
    const int is_hold,
    int64_t* out_sequences,    // [PLACEMENT_SLOTS * max_len], PAD-filled by caller
    int32_t* out_landing_rows  // [PLACEMENT_SLOTS], -1 = empty
) {
    if (!initialized) init_pieces();

    // Scratch is stack-local so this entry is reentrant: the C MCTS engine calls it from
    // OpenMP-parallel leaf enumeration. ~52KB/call. (init_pieces must be primed once
    // single-threaded before any parallel call, see mcts_create.)
    StateMeta meta[STATE_SPACE];
    bool visited[STATE_SPACE];
    int queue[QUEUE_CAPACITY];

    for(int i=0; i<STATE_SPACE; i++) {
        visited[i] = false;
        meta[i].parent = -1;
    }
    for(int i=0; i<PLACEMENT_SLOTS; i++) out_landing_rows[i] = -1;

    int max_depth = max_len - 2 - (is_hold != 0);
    if (max_depth < 0) return;

    int start_state = encode_state(start_row, start_col, start_rot, piece_type);
    if (start_state == -1 || check_collision(board_rows, board_height, piece_type, start_rot, start_row, start_col)) {
        return;
    }

    int head = 0, tail = 0;
    queue[tail++] = start_state;
    visited[start_state] = true;
    meta[start_state] = (StateMeta){.parent = -1, .last_move = KEY_START};

    while(head != tail) {
        int curr_state = queue[head++];
        head %= QUEUE_CAPACITY;

        int r, c, rot;
        decode_state(curr_state, &r, &c, &rot, piece_type);
        int depth = meta[curr_state].depth;

        int land_r = hard_drop_row(board_rows, board_height, piece_type, rot, r, c);

        if (r == land_r) {
            int delta_sum = abs(meta[curr_state].delta_row) + abs(meta[curr_state].delta_col);
            int spin_type = compute_spin_type(board_rows, board_height, piece_type, rot, land_r,
                                              c, meta[curr_state].delta_r, delta_sum);
            int norm_col = c + PIECES[piece_type].orientations[rot].min_col;
            int slot = rot * 40 + norm_col * 4 + spin_type;
            if (slot >= 0 && slot < PLACEMENT_SLOTS &&
                (out_landing_rows[slot] < 0 || land_r > out_landing_rows[slot])) {
                out_landing_rows[slot] = land_r;
                write_sequence(meta, curr_state, is_hold, max_len,
                               &out_sequences[(size_t)slot * max_len]);
            }
        }

        if (depth > max_depth) continue;

        bfs_expand(board_rows, board_height, piece_type, curr_state, r, c, rot, depth,
                   depth == max_depth, meta, visited, queue, &tail);
    }
}

// Every unique resting placement (rot, norm_col, landing_row, spin) reachable from the
// start state; distinct landing rows are separate entries. BFS rules match
// find_placement_candidates_c (max_len-derived depth, 4-way spin detection, no
// visibility filter). Returns the count written (capped at max_out). out_sequences may
// be NULL; when non-NULL it is a caller-PAD-filled [max_out * max_len] buffer receiving
// one key sequence per placement.
int find_unique_placements_c(
    const uint16_t* board_rows,
    const int board_height,
    const int piece_type,
    const int start_row,
    const int start_col,
    const int start_rot,
    const int max_len,
    const int is_hold,
    const int max_out,
    int32_t* out_rot,
    int32_t* out_norm_col,
    int32_t* out_landing_row,
    int32_t* out_spin,
    int64_t* out_sequences
) {
    if (!initialized) init_pieces();
    if (max_out <= 0 || !out_rot || !out_norm_col || !out_landing_row || !out_spin)
        return 0;

    int max_depth = max_len - 2 - (is_hold != 0);
    if (max_depth < 0) return 0;

    StateMeta meta[STATE_SPACE];
    bool visited[STATE_SPACE];
    int queue[QUEUE_CAPACITY];

    for (int i = 0; i < STATE_SPACE; i++) {
        visited[i] = false;
        meta[i].parent = -1;
    }

    int start_state = encode_state(start_row, start_col, start_rot, piece_type);
    if (start_state == -1 ||
        check_collision(board_rows, board_height, piece_type, start_rot, start_row,
                        start_col)) {
        return 0;
    }

    int head = 0, tail = 0;
    queue[tail++] = start_state;
    visited[start_state] = true;
    meta[start_state] = (StateMeta){.parent = -1, .last_move = KEY_START};

    int n_out = 0;

    while (head != tail) {
        int curr_state = queue[head++];
        head %= QUEUE_CAPACITY;

        int r, c, rot;
        decode_state(curr_state, &r, &c, &rot, piece_type);
        int depth = meta[curr_state].depth;

        int land_r = hard_drop_row(board_rows, board_height, piece_type, rot, r, c);

        if (r == land_r) {
            int delta_sum =
                abs(meta[curr_state].delta_row) + abs(meta[curr_state].delta_col);
            int spin_type = compute_spin_type(board_rows, board_height, piece_type, rot,
                                              land_r, c, meta[curr_state].delta_r,
                                              delta_sum);
            const PieceOrientation* ori = &PIECES[piece_type].orientations[rot];
            int norm_col = c + ori->min_col;
            int norm_row = land_r + ori->min_row;

            // Dedup on occupied cells: equal shape_key at the same normalised anchor and
            // spin type is the same placement.
            bool dup = false;
            for (int i = 0; i < n_out; i++) {
                const PieceOrientation* oi =
                    &PIECES[piece_type].orientations[out_rot[i]];
                if (out_spin[i] == spin_type && out_norm_col[i] == norm_col &&
                    out_landing_row[i] + oi->min_row == norm_row &&
                    oi->shape_key == ori->shape_key) {
                    dup = true;
                    break;
                }
            }
            if (!dup && n_out < max_out) {
                out_rot[n_out] = rot;
                out_norm_col[n_out] = norm_col;
                out_landing_row[n_out] = land_r;
                out_spin[n_out] = spin_type;
                if (out_sequences) {
                    write_sequence(meta, curr_state, is_hold, max_len,
                                   &out_sequences[(size_t)n_out * max_len]);
                }
                n_out++;
            }
        }

        if (depth > max_depth) continue;

        bfs_expand(board_rows, board_height, piece_type, curr_state, r, c, rot, depth,
                   depth == max_depth, meta, visited, queue, &tail);
    }
    return n_out;
}

enum {
    LOCK_NO_ROTATION,
    LOCK_SHORT_ROTATION,
    LOCK_LONG_ROTATION,
    LOCK_PROVENANCES,
    LOCK_STATES = STATE_SPACE * LOCK_PROVENANCES,
    LOCK_SPIN_TYPES = SPIN_ALL_MINI + 1,
};

typedef struct {
    int16_t parent;
    uint8_t key;
    uint8_t depth;
} LockState;

static int lock_pose_index(int norm_row, int norm_col, int rot) {
    return (norm_row * BOARD_COLS + norm_col) * ROTATIONS + rot;
}

static void write_lock_keys(const LockState* states, int state, bool hold,
                            LockPath* out) {
    int end = states[state].depth + hold;
    out->length = end + 1;
    out->keys[end] = KEY_HARD_DROP;
    for (int i = end - 1; i >= hold; i--) {
        out->keys[i] = states[state].key;
        state = states[state].parent;
    }
    if (hold) out->keys[0] = KEY_HOLD;
}

int enumerate_bounded_lock_paths_c(const uint16_t* board, int height, int piece,
                                    int start_row, int start_col, bool hold,
                                    bool direct_only, int max_keys,
                                    int capacity, LockPath* out) {
    init_pieces();
    if (piece < PIECE_I || piece > PIECE_Z || height < 1 || height > BOARD_ROWS)
        return -1;
    if (max_keys > LOCK_MAX_KEYS) max_keys = LOCK_MAX_KEYS;
    int max_depth = max_keys - 1 - hold;
    if (max_depth < 0 || check_collision(board, height, piece, 0, start_row, start_col))
        return 0;

    const PieceOrientation* orientations = PIECES[piece].orientations;
    int canonical_rotation[ROTATIONS];
    for (int rot = 0; rot < ROTATIONS; rot++) {
        int r = 0;
        while (orientations[r].shape_key != orientations[rot].shape_key) r++;
        canonical_rotation[rot] = r;
    }

    LockState states[LOCK_STATES];
    for (int i = 0; i < LOCK_STATES; i++) states[i].parent = -1;
    int16_t queue[LOCK_STATES];
    bool emitted[STATE_SPACE][LOCK_SPIN_TYPES] = {false};
    int start_pose = lock_pose_index(start_row + orientations[0].min_row,
                                     start_col + orientations[0].min_col, 0);
    int start = start_pose * LOCK_PROVENANCES + LOCK_NO_ROTATION;
    states[start] = (LockState){.parent = start};
    queue[0] = start;

    if (direct_only && max_depth > 2) max_depth = 2;
    int last_move = direct_only ? KEY_DAS_RIGHT : KEY_SOFT_DROP;
    int count = 0;
    int tail = 1;
    for (int head = 0; head < tail; head++) {
        int state = queue[head];
        int provenance = state % LOCK_PROVENANCES;
        int pose = state / LOCK_PROVENANCES;
        int rot = pose % ROTATIONS;
        int norm_col = (pose / ROTATIONS) % BOARD_COLS;
        int row = pose / (ROTATIONS * BOARD_COLS) - orientations[rot].min_row;
        int col = norm_col - orientations[rot].min_col;
        int landing_row = hard_drop_row(board, height, piece, rot, row, col);
        int spin = SPIN_NONE;
        if (row == landing_row && provenance != LOCK_NO_ROTATION) {
            int kick_distance = provenance == LOCK_LONG_ROTATION ? 3 : 0;
            spin = compute_spin_type(board, height, piece, rot, row, col, 1,
                                     kick_distance);
        }

        int landing_pose = lock_pose_index(landing_row + orientations[rot].min_row,
                                           norm_col, canonical_rotation[rot]);
        if (!emitted[landing_pose][spin]) {
            if (count >= capacity) return -1;
            emitted[landing_pose][spin] = true;
            out[count] = (LockPath){rot, norm_col, landing_row, spin, 0, {0}};
            write_lock_keys(states, state, hold, &out[count++]);
        }

        int depth = states[state].depth;
        if (depth >= max_depth) continue;

        for (int key = KEY_TAP_LEFT; key <= last_move; key++) {
            int next_row = row, next_col = col, next_rot = rot;
            int delta_rot = key_destination(board, height, piece, key, &next_row,
                                            &next_col, &next_rot);
            int next_provenance = LOCK_NO_ROTATION;
            if (delta_rot) {
                int distance = abs(next_row - row) + abs(next_col - col);
                next_provenance = piece == PIECE_T && distance > 2
                                      ? LOCK_LONG_ROTATION : LOCK_SHORT_ROTATION;
            } else if (!is_rotation_key(key) && next_row == row && next_col == col &&
                       provenance != LOCK_NO_ROTATION) {
                // A blocked translation clears kick distance and keeps rotation status.
                next_provenance = LOCK_SHORT_ROTATION;
            }

            const PieceOrientation* ori = &orientations[next_rot];
            int next_pose = lock_pose_index(next_row + ori->min_row,
                                            next_col + ori->min_col, next_rot);
            int next = next_pose * LOCK_PROVENANCES + next_provenance;
            if (states[next].parent != -1) continue;
            states[next] = (LockState){.parent = state, .key = key, .depth = depth + 1};
            queue[tail++] = next;
        }
    }
    return count;
}

int enumerate_lock_paths_c(const uint16_t* board, int piece, int start_row,
                           int start_col, bool hold, bool direct_only,
                           int capacity, LockPath* out) {
    return enumerate_bounded_lock_paths_c(board, BOARD_ROWS, piece, start_row, start_col,
                                           hold, direct_only, LOCK_MAX_KEYS, capacity, out);
}
