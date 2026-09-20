#include <assert.h>
#include "../tetrisenv/TetrisEnv/b2b_search.c"

int main(void) {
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
