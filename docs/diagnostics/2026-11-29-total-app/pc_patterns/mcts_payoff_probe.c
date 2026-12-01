#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

float probe_credit(float attack, int before, int after, bool dead) {
    return mcts_total_attack(attack, before, after, dead);
}

int probe_path(const uint16_t* board, int active, int hold, const int* queue,
               int bank, int combo, int rng, const int* bag, int bag_count,
               const int* desc, int n, float gamma, float root_value, float leaf_value,
               float* outputs) {
    MEngine* engine = mcts_create(1, 40, 5, 50, 1, 1, 1, 1.5f, gamma, .006f,
                                  0.f, 1.f, 15, n + 1, 1, 1.f, 0.f, 1,
                                  0.f, 0.f, .4f, 0.f, 0.f, 0, 0.f);
    if (!mcts_configure(engine,n,1,.1f)) return -1;
    mcts_set_total_attack_credit(engine,1);
    mcts_set_root(engine,0,board,active,hold,queue,5,bank,combo,rng,bag,bag_count,
                  NULL,NULL,NULL,0);
    MTree* tree=&engine->trees[0];
    MNode* current=tree->root;
    current->expanded=true;
    current->value=root_value;
    int depth=0;
    for (; depth<n; ++depth) {
        MState exact=current->st;
        bool dead=false,plain=false;
        int clears=0, pc=0;
        float credit=0;
        const int* move=desc+5*depth;
        float attack=mcts_apply_step(&exact,&engine->cfg,move,&dead,&credit,&plain,
                                    &clears,&pc);
        current->n_legal=1;
        current->legal[0]=0;
        current->prior[0]=1;
        memcpy(current->desc[0],move,5*sizeof(*move));
        current->risk->breaks[0]=current->st.b2b>=0 && exact.b2b==-1;
        current->risk->immediate_death[0]=dead;
        mcts_collect_round(tree,&engine->cfg);
        if (tree->error || !current->child[0]) break;
        MNode* next=current->child[0];
        if (memcmp(&next->st,&exact,sizeof(exact))!=0) break;
        float* row=outputs+depth*10;
        row[0]=attack; row[1]=exact.b2b; row[2]=exact.combo;
        row[3]=clears; row[4]=pc; row[5]=next->terminal;
        row[6]=current->edge_reward[0];
        if (tree->n_pending) {
            if (tree->n_pending!=1 || tree->pending[0]!=next) break;
            next->expanded=true;
            next->awaiting_eval=false;
            next->value=leaf_value;
            mtree_revert_vloss(tree->path[0],tree->path_len[0],engine->cfg.vloss);
            mtree_backup(tree,&engine->cfg,tree->path[0],tree->path_len[0],leaf_value);
        }
        mtree_refresh_values(tree,&engine->cfg);
        row[7]=tree->root->Q[0]; row[8]=tree->root->continuation_value;
        row[9]=tree->root->N[0];
        current=next;
        if (dead && depth+1!=n) break;
    }
    mcts_destroy(engine);
    return depth;
}

int probe_complete_root(const uint16_t* board, int active, int hold, int preview,
                        int bank, int combo, int* out_desc, double* elapsed) {
    MConfig cfg = {.board_height = 40, .queue_size = 5, .max_holes = 50,
                   .max_len = 15, .risk_gate = 1};
    MRisk risk = {0};
    MNode node = {.st = {.active = active, .hold = hold,
                         .queue = {preview}, .qlen = 1, .b2b = bank, .combo = combo},
                  .risk = &risk};
    memcpy(node.st.board, board, sizeof(node.st.board));
    b2b_init_pieces();
    mcts_enumerate(&node, &cfg);
    int old = node.n_legal;
    double start = omp_get_wtime();
    mcts_complete_root_t_spins(&node, &cfg);
    *elapsed = omp_get_wtime() - start;
    for (int i = old; i < node.n_legal; i++)
        memcpy(out_desc + (i-old)*5, node.desc[node.legal[i]], 5*sizeof(*out_desc));
    return node.n_legal - old;
}
