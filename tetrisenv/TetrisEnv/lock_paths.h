#ifndef LOCK_PATHS_H
#define LOCK_PATHS_H

#include <stdbool.h>
#include <stdint.h>

#define LOCK_MAX_KEYS 15

typedef struct {
    int8_t rotation;
    int8_t norm_col;
    int8_t landing_row;
    int8_t spin;
    int8_t length;
    int8_t keys[LOCK_MAX_KEYS];
} LockPath;

bool washing_lock_c(const uint16_t* board, int piece, int start_row, bool hold,
                    int y, int x, LockPath* out);

int enumerate_lock_paths_c(const uint16_t* board, int piece, int start_row,
                           int start_col, bool hold, bool direct_only,
                           int capacity, LockPath* out);

int enumerate_bounded_lock_paths_c(const uint16_t* board, int height, int piece,
                                    int start_row, int start_col, bool hold,
                                    bool direct_only, int max_keys,
                                    int capacity, LockPath* out);

#endif
