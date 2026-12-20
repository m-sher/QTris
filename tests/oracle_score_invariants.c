#include <assert.h>
#include "../tetrisenv/TetrisEnv/b2b_search.c"

static void left_wall_spin_clear(void) {
    uint16_t board[BOARD_ROWS] = {0};
    uint16_t reachable[BOARD_ROWS];
    int landing = BOARD_ROWS - 3;
    int upcoming[] = {PIECE_T};
    int queue_count[8] = {[PIECE_T] = 1};

    b2b_init_pieces();
    assert(b2b_clear_sky(board, PIECE_T, 1, landing, -1));
    assert(b2b_clear_sky(board, PIECE_I, 1, BOARD_ROWS - 4, -2));
    board[BOARD_ROWS - 5] = 1;
    assert(!b2b_clear_sky(board, PIECE_T, 1, landing, -1));
    assert(!b2b_clear_sky(board, PIECE_I, 1, BOARD_ROWS - 4, -2));
    board[BOARD_ROWS - 5] = 0;

    board[BOARD_ROWS - 1] = 0x3fe;
    compute_reachability(board, BOARD_ROWS, BOARD_ROWS - 1, reachable);
    ImmobilePlacementResult result = count_immobile_placements(
        board, BOARD_ROWS, reachable, upcoming, 1, queue_count);
    assert(result.best_pt == PIECE_T && result.best_rot == 1);
    assert(result.best_r == landing && result.best_c == -1 && result.best_lines == 1);
    assert(result.weighted_immobile_clearing == 1 && result.weighted_immobile_lines == 1);
    assert(detect_t_spin(board, BOARD_ROWS, landing, -1, 1, 0) == SPIN_T_MINI);
    lock_piece_on_board(board, BOARD_ROWS, result.best_pt, result.best_rot,
                        result.best_r, result.best_c);
    assert(clear_lines(board, BOARD_ROWS) == result.best_lines);
    assert(board[BOARD_ROWS - 2] == 1 && board[BOARD_ROWS - 1] == 3);
}

static int root_at(const int* actions, const int* rows, int count, int action, int row) {
    for (int i = 0; i < count; i++)
        if (actions[i] == action && rows[i] == row) return i;
    return -1;
}

static void exact_beam_keeps_rotation_provenance(void) {
    uint16_t board[BOARD_ROWS] = {
        [36] = 3, [37] = 627, [38] = 1009, [39] = 1019
    };
    int queue[] = {PIECE_O, PIECE_I, PIECE_S, PIECE_I, PIECE_J};
    int choice, count, actions[MAX_PLACEMENTS], rows[MAX_PLACEMENTS];
    int64_t best[LOCK_MAX_KEYS], keys[MAX_PLACEMENTS * LOCK_MAX_KEYS];
    float scores[MAX_PLACEMENTS];
    const int plain = 1 * 40 + 2 * 4 + SPIN_NONE;
    const int mini = 1 * 40 + 2 * 4 + SPIN_T_MINI;

    b2b_search_c(board, BOARD_ROWS, PIECE_T, PIECE_N, queue, 5, 3, -1, 0, 1,
                 0, 1, 16, LOCK_MAX_KEYS, &choice, best, MAX_PLACEMENTS,
                 &count, actions, scores, keys, rows);
    assert(root_at(actions, rows, count, plain, 37) >= 0);
    assert(root_at(actions, rows, count, mini, 37) == -1);

    b2b_search_with_options_c(
        board, BOARD_ROWS, PIECE_T, PIECE_N, queue, 5, 3, -1, 0, 1,
        0, 1, 16, LOCK_MAX_KEYS, &choice, best, MAX_PLACEMENTS,
        &count, actions, scores, keys, rows, true, true, 50);
    int mini_root = root_at(actions, rows, count, mini, 37);
    int plain_root = root_at(actions, rows, count, plain, 37);
    assert(mini_root >= 0 && scores[mini_root] > ROOT_UNEXPLORED_SCORE);
    assert(plain_root >= 0 && scores[plain_root] == ROOT_UNEXPLORED_SCORE);
    const int64_t expected[] = {
        KEY_START, KEY_TAP_LEFT, KEY_ANTICLOCKWISE, KEY_SOFT_DROP,
        KEY_CLOCKWISE, KEY_CLOCKWISE, KEY_HARD_DROP
    };
    const int64_t* sequence = &keys[mini_root * LOCK_MAX_KEYS];
    assert(memcmp(sequence, expected, sizeof(expected)) == 0);
    assert(sequence[7] == KEY_PAD);
    uint16_t after[BOARD_ROWS];
    memcpy(after, board, sizeof(after));
    int clears, bank, combo;
    float attack;
    b2b_lock_score_c(after, BOARD_ROWS, PIECE_T, 1, 2, 37, SPIN_T_MINI, 3, -1,
                    false, &clears, &attack, &bank, &combo);
    assert(clears == 1 && attack == 1 && bank == 4 && combo == 0);
    assert(after[37] == 3 && after[38] == 631 && after[39] == 1021);

    b2b_search_with_options_c(
        board, BOARD_ROWS, PIECE_T, PIECE_N, queue, 5, 3, -1, 0, 1,
        0, 1, 16, 6, &choice, best, MAX_PLACEMENTS,
        &count, actions, scores, keys, rows, true, false, -1);
    assert(root_at(actions, rows, count, mini, 37) == -1);
    for (int i = 0; i < count; i++) {
        const int64_t* sequence = &keys[i * 6];
        assert(sequence[0] == KEY_START);
        bool dropped = false;
        for (int k = 1; k < 6; k++) {
            if (dropped) assert(sequence[k] == KEY_PAD);
            if (sequence[k] == KEY_HARD_DROP) dropped = true;
        }
        assert(dropped);
    }

    b2b_search_with_options_c(
        board, BOARD_ROWS, PIECE_T, PIECE_N, queue, 5, 3, -1, 0, 1,
        0, 1, 16, LOCK_MAX_KEYS, &choice, best, MAX_PLACEMENTS,
        &count, actions, scores, keys, rows, true, false, 0);
    mini_root = root_at(actions, rows, count, mini, 37);
    if (count) assert(mini_root >= 0 && scores[mini_root] == ROOT_UNEXPLORED_SCORE);
    else assert(choice == -1);
}

static void seven_bag_matches_python(void) {
    static const struct {
        int64_t seed;
        int bags[2][7];
    } cases[] = {
        {5, {{PIECE_O, PIECE_T, PIECE_I, PIECE_L, PIECE_J, PIECE_S, PIECE_Z},
             {PIECE_Z, PIECE_I, PIECE_S, PIECE_J, PIECE_T, PIECE_O, PIECE_L}}},
        {42, {{PIECE_O, PIECE_T, PIECE_I, PIECE_L, PIECE_J, PIECE_S, PIECE_Z},
              {PIECE_I, PIECE_J, PIECE_Z, PIECE_L, PIECE_O, PIECE_S, PIECE_T}}},
        {739806647, {{PIECE_O, PIECE_S, PIECE_L, PIECE_Z, PIECE_I, PIECE_J, PIECE_T},
                     {PIECE_O, PIECE_S, PIECE_Z, PIECE_I, PIECE_L, PIECE_T, PIECE_J}}},
        {1237410126, {{PIECE_S, PIECE_Z, PIECE_L, PIECE_T, PIECE_I, PIECE_J, PIECE_O},
                      {PIECE_L, PIECE_O, PIECE_T, PIECE_I, PIECE_Z, PIECE_J, PIECE_S}}},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        TetrioRNG rng = {.t = cases[i].seed};
        for (int j = 0; j < 2; j++) {
            int bag[7];
            rng_next_bag(&rng, bag);
            assert(memcmp(bag, cases[i].bags[j], sizeof(bag)) == 0);
        }
    }
}

int main(void) {
    seven_bag_matches_python();
    left_wall_spin_clear();
    exact_beam_keeps_rotation_provenance();
    float scores[4];
    SearchState shallow[] = {
        {.depth0_placement_idx = 0, .score = 100},
        {.depth0_placement_idx = 1, .score = 10},
        {.depth0_placement_idx = 1, .score = 20},
    };
    record_root_frontier(scores, 4, shallow, 3);
    assert(scores[0] == 100 && scores[1] == 20);
    assert(scores[2] == ROOT_UNEXPLORED_SCORE && scores[2] > -1e29f);
    SearchState final[] = {
        {.depth0_placement_idx = 0, .score = -10, .sort_hash = 1},
        {.depth0_placement_idx = 1, .score = 25, .sort_hash = 2},
        {.depth0_placement_idx = 2, .score = 25, .sort_hash = 3},
    };
    record_root_frontier(scores, 4, final, 3);
    assert(scores[0] == -10 && scores[1] == 25 && scores[2] == 25);
    assert(scores[3] == ROOT_UNEXPLORED_SCORE);
    int count = finalize_beam(final, 3, 1);
    assert(count == 1 && final[0].depth0_placement_idx == 1);
    assert(scores[final[0].depth0_placement_idx] == final[0].score);
    assert(scores[2] == 25);
    record_root_frontier(scores, 4, final, 0);
    for (int i = 0; i < 4; i++) assert(scores[i] == ROOT_UNEXPLORED_SCORE);
    return 0;
}
