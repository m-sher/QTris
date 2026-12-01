#include <limits.h>
#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

enum { MaxFinishLocks=14, FinishPaths=SURVIVAL_LOCK_CAPACITY+BOARD_COLS, NoScore=-1000 };
typedef struct {
    const int *raw;
    int required_hold, cap, nodes, horizon;
    /* The scored suffix begins at the recorded combo. */
    int bonus[MaxFinishLocks+1][8][25][MaxFinishLocks+1];
    int start_combo;
    uint16_t *boards;
    int *effects, *holds;
    int8_t *keys;
    LockPath (*paths)[FinishPaths];
} FinishSearch;

static int optimistic_credit(FinishSearch *s, int ply, int hand, int rows, int run) {
    if (ply==s->horizon)
        return !rows && (!s->required_hold || hand==s->required_hold) ? 0 : NoScore;
    /* The run counts prior consecutive clears. If no build has yet occurred,
       its actual length also includes the combo at the opening of the suffix. */
    int *cached=&s->bonus[ply][hand][rows][run];
    if (*cached!=INT_MIN) return *cached;
    int combo=run==ply ? s->start_combo+ply : run-1;
    int best=NoScore;
    for (int swap=0;swap<2;++swap) {
        int kind=swap ? hand : s->raw[ply], next=swap ? s->raw[ply] : hand;
        int tail=optimistic_credit(s,ply+1,next,rows,0);
        if (tail>best) best=tail;
        int max=kind==PIECE_O ? 0 : kind==PIECE_I ? 4 : 3;
        for (int cleared=1;cleared<=max && cleared<=rows;++cleared) {
            int base=kind==PIECE_T ? 1+2*cleared : cleared==4 ? 5 : cleared;
            int attack=combo>0 ? base*(4+combo)/4 : base;
            tail=optimistic_credit(s,ply+1,next,rows-cleared,run+1);
            if (tail>=0 && tail+attack+1>best) best=tail+attack+1;
        }
    }
    return *cached=best;
}

static bool finish_play(FinishSearch *s, int ply, const uint16_t *board, int hand,
                        int bank, int combo, int rows, int need, int run) {
    int upper=optimistic_credit(s,ply,hand,rows,run);
    if (upper<0 || upper<need) return false;
    if (ply==s->horizon) return true;
    for (int swap=0;swap<2;++swap) {
        int kind=swap ? hand : s->raw[ply], after_hand=swap ? s->raw[ply] : hand;
        if (swap && hand==kind && hand==s->raw[ply]) continue;
        LockPath *paths=s->paths[ply];
        int count=survival_lock_paths(board,kind,swap,paths);
        if (count<0) { s->nodes=s->cap; return false; }
        for (int i=0;i<count;++i) {
            if (++s->nodes>=s->cap) return false;
            LockPath *p=paths+i;
            uint16_t *after=s->boards+ply*BOARD_ROWS;
            memcpy(after,board,BOARD_ROWS*sizeof(*board));
            int cleared,b,c; float attack;
            b2b_lock_score_c(after,BOARD_ROWS,kind,p->rotation,p->norm_col,
                p->landing_row,p->spin,bank,combo,&cleared,&attack,&b,&c);
            if (cleared>rows || b<bank || board_topped_out(after,BOARD_ROWS)) continue;
            int h=max_stack_height_c(after,BOARD_ROWS);
            if (!h || count_enclosed_cells(after,h)>50) continue;
            if (!finish_play(s,ply+1,after,after_hand,b,c,rows-cleared,
                             need-(int)attack-b+bank,cleared ? run+1 : 0)) {
                if (s->nodes>=s->cap) return false;
                continue;
            }
            int effect[5]={b,c,cleared,(int)attack,0};
            memcpy(s->effects+5*ply,effect,sizeof(effect));
            memcpy(s->keys+LOCK_MAX_KEYS*ply,p->keys,p->length);
            s->holds[ply]=after_hand;
            return true;
        }
    }
    return false;
}

int stock_neutral_finish_horizon(int horizon, const uint16_t *board, const int *raw,
                                 int hand, int bank, int combo, int rows, int need,
                                 int end_hand, int cap, int *stats, uint16_t *boards,
                                 int *effects, int *holds, int8_t *keys) {
    if (horizon<1 || horizon>MaxFinishLocks || rows<0 || rows>24 || bank<4 ||
        hand<1 || hand>7 || end_hand<0 || end_hand>7) return -1;
    if (!b2b_initialized) b2b_init_pieces();
    FinishSearch s={.horizon=horizon,.raw=raw,.start_combo=combo,
                    .required_hold=end_hand,.cap=cap,
                    .boards=boards,.effects=effects,.holds=holds,.keys=keys};
    for (int i=0;i<=horizon;++i)
        for (int h=0;h<8;++h)
            for (int r=0;r<=24;++r)
                for (int c=0;c<=horizon;++c) s.bonus[i][h][r][c]=INT_MIN;
    stats[1]=optimistic_credit(&s,0,hand,rows,0);
    if (stats[1]<need) return -2;
    s.paths=malloc(horizon*sizeof(*s.paths));
    if (!s.paths) return -1;
    memset(keys,11,horizon*LOCK_MAX_KEYS);
    bool ok=finish_play(&s,0,board,hand,bank,combo,rows,need,0);
    free(s.paths); stats[0]=s.nodes;
    return ok ? 1 : s.nodes>=cap ? 2 : 0;
}

int stock_neutral_finish(const uint16_t *board,const int *raw,int hand,int bank,
                         int combo,int rows,int need,int end_hand,int cap,int *stats,
                         uint16_t *boards,int *effects,int *holds,int8_t *keys) {
    return stock_neutral_finish_horizon(6,board,raw,hand,bank,combo,rows,need,
                                        end_hand,cap,stats,boards,effects,holds,keys);
}
