#include "column_terminal_folded.h"

#define terminal_prefix_init terminal_known_prefix_init
#include "column_terminal_prefix.h"
#undef terminal_prefix_init

static bool terminal_wild_ready;

static uint64_t terminal_reserve_words(int left, int current, int hand, int next) {
    uint64_t words = 0;
    for (int switches = 0; switches < (1 << (left - 1)); ++switches) {
        int active = current, held = hand;
        int value = 0, weight = 1;
        for (int d = 0; d + 1 < left; ++d) {
            bool swap = (switches >> d) & 1;
            value += ((swap ? held : active) - 1) * weight;
            if (swap) held = active;
            active = next;
            weight *= 7;
        }
        value += (held - 1) * weight;
        words |= UINT64_C(1) << (value & 63);
    }
    return words;
}

void terminal_prefix_init(void) {
    if (terminal_wild_ready) return;
    terminal_known_prefix_init();
    for (int hand = 1; hand <= 7; ++hand) {
        public_words[1][0][hand][0][0] = terminal_reserve_words(1, 0, hand, 0);
        for (int active = 1; active <= 7; ++active) {
            public_words[2][active][hand][0][0] =
                terminal_reserve_words(2, active, hand, 0);
            for (int next = 1; next <= 7; ++next)
                public_words[3][active][hand][next][0] =
                    terminal_reserve_words(3, active, hand, next);
        }
    }
    terminal_wild_ready = true;
}

static void terminal_visible_tail(int32_t *tail, int length, const int32_t *raw,
                                  int supply, int draw) {
    for (int i = 0; i < length; ++i)
        tail[i] = draw + i < supply ? raw[draw + i] : 0;
}
