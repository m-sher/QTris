#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

/* A seven-bag boundary reveals six pieces and determines the seventh. Search
   only this bag for the supplied scoring schedule with the same ending hold. */
enum { BagLocks = 7, BagPaths = SURVIVAL_LOCK_CAPACITY + BOARD_COLS };
typedef struct {
    const int *raw, *events;
    int first_hold, nodes, cap, deepest;
    bool feasible[BagLocks+1][8];
    uint16_t *boards;
    int *effects, *holds;
    int8_t *keys;
    LockPath (*paths)[BagPaths];
} BagSearch;

static bool piece_fits(int event, int kind) {
    if (event == 0) return kind != PIECE_T;
    if (event == 1) return kind != PIECE_O && kind != PIECE_T;
    return kind == PIECE_T;
}

static bool play_bag(BagSearch *s, int ply, const uint16_t *board, int held,
                     int bank, int combo) {
    if (ply > s->deepest) s->deepest = ply;
    if (ply == BagLocks) return held == s->first_hold;
    int raw = s->raw[ply], event = s->events[ply];
    for (int swap = 0; swap < 2; ++swap) {
        int kind = swap ? held : raw, hand = swap ? raw : held;
        if ((swap && held == raw) || !piece_fits(event, kind) ||
            !s->feasible[ply+1][hand]) continue;
        LockPath *paths = s->paths[ply];
        int count = survival_lock_paths(board, kind, swap, paths);
        if (count < 0) { s->nodes = s->cap; return false; }
        for (int i = 0; i < count; ++i) {
            if (++s->nodes >= s->cap) return false;
            LockPath *path = paths+i;
            if ((event == 1 && path->spin != SPIN_ALL_MINI) ||
                (event >= 2 && path->spin != SPIN_T_FULL)) continue;
            uint16_t *after = s->boards + ply*BOARD_ROWS;
            memcpy(after, board, BOARD_ROWS*sizeof(*board));
            int lines, next_bank, next_combo;
            float attack;
            b2b_lock_score_c(after, BOARD_ROWS, kind, path->rotation, path->norm_col,
                             path->landing_row, path->spin, bank, combo,
                             &lines, &attack, &next_bank, &next_combo);
            int expected = event == 3 ? 2 : event != 0;
            if (lines != expected || next_bank != bank + (lines > 0) ||
                board_topped_out(after, BOARD_ROWS)) continue;
            int height = max_stack_height_c(after, BOARD_ROWS);
            if (!height || count_enclosed_cells(after, height) > 50) continue;
            if (!play_bag(s, ply+1, after, hand, next_bank, next_combo)) {
                if (s->nodes >= s->cap) return false;
                continue;
            }
            int effect[5] = {next_bank,next_combo,lines,(int)attack,0};
            memcpy(s->effects+ply*5, effect, sizeof(effect));
            s->holds[ply] = hand;
            memcpy(s->keys+ply*LOCK_MAX_KEYS, path->keys, path->length);
            return true;
        }
    }
    return false;
}

int five_bag_geometry(const uint16_t *board, const int *raw, const int *events,
                      int held, int bank, int combo, int cap,
                      int *stats, uint16_t *boards, int *effects, int *holds, int8_t *keys) {
    if (!b2b_initialized) b2b_init_pieces();
    BagSearch s = {.raw=raw,.events=events,.first_hold=held,.cap=cap,
                   .boards=boards,.effects=effects,.holds=holds,.keys=keys};
    s.feasible[BagLocks][held] = true;
    for (int i=BagLocks-1;i>=0;--i)
        for (int h=1;h<=7;++h)
            s.feasible[i][h]=(piece_fits(events[i],raw[i]) && s.feasible[i+1][h]) ||
                             (piece_fits(events[i],h) && s.feasible[i+1][raw[i]]);
    if (!s.feasible[0][held]) return -2;
    s.paths = malloc(sizeof(*s.paths)*BagLocks);
    if (!s.paths) return -1;
    memset(keys,11,BagLocks*LOCK_MAX_KEYS);
    bool found = play_bag(&s,0,board,held,bank,combo);
    free(s.paths);
    stats[0]=s.nodes; stats[1]=s.deepest;
    return found ? 1 : s.nodes >= cap ? 2 : 0;
}
