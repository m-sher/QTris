/* Intersect physical first locks with the verified two-placement suffix words. */
#define main physical_two_entry
#include "terminal_index_physical.c"
#undef main

static uint64_t child_board(uint64_t board, const LockPath *path, int kind) {
    const PieceOrientation *shape = &B2B_PIECES[kind].orientations[path->rotation];
    if (path->landing_row + shape->min_row < BOARD_ROWS - 6) return UINT64_MAX;
    for (int dr = shape->min_row; dr <= shape->max_row; ++dr) {
        int y = BOARD_ROWS - 1 - path->landing_row - dr;
        uint64_t mask = shape->row_masks[dr] >> shape->min_col;
        board |= mask << (10 * y + path->norm_col);
    }
    uint64_t after = 0;
    int bits = 0, clears = 0;
    for (; board; board >>= 10) {
        unsigned row = board & 1023;
        if (row == 1023) ++clears;
        else { after |= (uint64_t)row << bits; bits += 10; }
    }
    if (clears && clears != 4 && !path->spin && after) return UINT64_MAX;
    return after;
}

static void append_words(uint8_t result[43], uint64_t suffix, int first) {
    while (suffix) {
        int code = 7 * __builtin_ctzll(suffix) + first;
        result[code >> 3] |= 1u << (code & 7);
        suffix &= suffix - 1;
    }
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "Usage: terminal_index_three CANDIDATES TWO WORDS OUT OUT_WORDS\n");
        return 1;
    }
    FILE *in = fopen(argv[1],"rb"), *two = fopen(argv[2],"rb"), *words = fopen(argv[3],"rb");
    if (!in || !two || !words || fseek(two,0,SEEK_END)) return 1;
    long bytes = ftell(two);
    if (bytes <= 0 || bytes % 12 || fseek(two,0,SEEK_SET)) return 1;
    size_t n = 0;
    PhysicalEnding *ends = malloc((size_t)(bytes / 12) * sizeof(*ends));
    LockPath *paths = malloc((SURVIVAL_LOCK_CAPACITY + BOARD_COLS) * sizeof(*paths));
    if (!ends || !paths) return 1;
    uint8_t row[12];
    while (fread(row,1,12,two)==12) {
        if (row[8] != 1 && row[8] != 2) return 1;
        uint64_t board = 0, mask = 0;
        int width = row[8] == 1 ? 1 : 7;
        memcpy(&board,row,8);
        if (fread(&mask,1,width,words)!=(size_t)width) return 1;
        if (row[8] == 2) ends[n++] = (PhysicalEnding){board, mask};
    }
    if (!feof(two) || fgetc(words) != EOF) return 1;
    fclose(two); fclose(words);
    FILE *out = fopen(argv[4],"wbx"), *recipes=fopen(argv[5],"wbx");
    if (!out || !recipes) return 1;
    b2b_init_pieces();
    uint64_t scanned=0, saved=0, calls=0, hits=0;
    uint8_t input[9];
    while (fread(input,1,9,in)==9) {
        ++scanned;
        uint64_t before;
        memcpy(&before,input,8);
        uint16_t board[BOARD_ROWS] = {0};
        for (int i=0;i<6;++i) board[BOARD_ROWS-1-i]=(before>>(10*i))&1023;
        uint8_t result[43]={0}, kinds=0;
        for (int kind=1;kind<=7;++kind) {
            if (!(input[8] & (1u<<(kind-1)))) continue;
            uint64_t suffix=0;
            for (int swap=0;swap<=1;++swap) {
                int count=survival_lock_paths(board,kind,swap,paths);
                if (count<0) return 1;
                ++calls;
                for (int j=0;j<count;++j) {
                    uint64_t after=child_board(before,&paths[j],kind);
                    if (after != UINT64_MAX) suffix |= final_words(ends,n,after);
                }
            }
            if (suffix) {
                kinds |= 1u<<(kind-1);
                append_words(result,suffix,kind-1);
            }
        }
        if (kinds) {
            uint8_t record[12] = {0};
            memcpy(record,&before,8);
            record[8]=3; record[10]=kinds;
            int count=0;
            for (int i=0;i<43;++i) count+=__builtin_popcount(result[i]);
            record[11]=count>255?255:count;
            if (fwrite(record,1,12,out)!=12 || fwrite(result,1,43,recipes)!=43) return 1;
            ++saved; hits+=count;
        }
        if (!(scanned & 262143)) {
            printf("checked %llu retained %llu\n",(unsigned long long)scanned,(unsigned long long)saved);
            fflush(stdout);
        }
    }
    if (!feof(in) || fclose(out) || fclose(recipes)) return 1;
    printf("checked %llu retained %llu words %llu enumerations %llu\n",
           (unsigned long long)scanned,(unsigned long long)saved,(unsigned long long)hits,
           (unsigned long long)calls);
    fclose(in); free(ends); free(paths);
    return 0;
}
