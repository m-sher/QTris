#include "../../../../tetrisenv/TetrisEnv/b2b_search.c"

typedef struct {
    double depth, discount, terminal;
} DepthMix;

static void depth_mix(const MNode* node, const MConfig* cfg, int depth,
                      double incoming, double mass, bool refreshed,
                      DepthMix* mix) {
    uint8_t eligible[MCAP];
    mcts_admit(node, cfg, eligible);
    double total = 0;
    for (int k = 0; k < node->n_legal; k++) {
        int slot = node->legal[k];
        if (!refreshed || eligible[slot]) total += node->N[slot];
    }
    double denom = refreshed ? total : incoming;
    if (total > 0) {
        for (int k = 0; k < node->n_legal; k++) {
            int slot = node->legal[k];
            double count = node->N[slot];
            if (count > 0 && (!refreshed || eligible[slot])) {
                depth_mix(node->child[slot], cfg, depth + 1, count,
                          mass * count / denom, refreshed, mix);
            }
        }
    }
    double stop = denom > 0 ? mass * (1 - total / denom) : mass;
    mix->depth += stop * depth;
    mix->discount += stop * pow(cfg->gamma, depth);
    if (node->terminal) mix->terminal += stop;
}

static void child_logits(const MNode* leaf, const MConfig* cfg, float* logits) {
    MConfig shape = *cfg;
    shape.w_height = 2;
    shape.w_holes = 4;
    shape.w_bumpiness = 1;
    for (int k = 0; k < leaf->n_legal; k++) {
        int slot = leaf->legal[k];
        MState next = leaf->st;
        bool dead, plain;
        float credit;
        float attack = mcts_apply_step(&next, cfg, leaf->desc[slot], &dead, &credit,
                                       &plain, NULL, NULL);
        logits[slot] = .35f * mcts_total_attack(attack, leaf->st.b2b, next.b2b, dead)
                       - mcts_board_penalty(&shape, next.board);
    }
}

static int root_logits(MNode* root, const int* moves, const float* prior,
                       int count, int* identity, float* logits) {
    int matched = 0;
    for (int k = 0; k < root->n_legal; k++) {
        int slot = root->legal[k];
        for (int j = 0; j < count; j++) {
            if (memcmp(root->desc[slot], moves + 5*j, 5*sizeof(int))) continue;
            identity[slot] = j;
            logits[slot] = prior[j];
            root->legal[matched++] = slot;
            break;
        }
    }
    root->n_legal = matched;
    return matched;
}

int probe_mcts_depth(const uint16_t* board, const int* pieces, int bank, int combo,
                     int64_t rng, const int* bag, int bag_count,
                     const int* moves, const float* prior, int count, int sims,
                     float constant_value, float value_offset, float center_rate,
                     int center_leaves, float* output, int* metadata) {
    const float gamma = .97f, reward_scale = .006f;
    const float shift = center_rate * reward_scale / (1 - gamma);
    const float w_b2b = shift / B2B_POTENTIAL_CAP;
    MEngine* engine = mcts_create(1, 40, 5, 50, 1, 1, 1, 1.5f, gamma, reward_scale,
                                  0.f, 1.f, 15, sims + 1, 16, 1.f, w_b2b, 1,
                                  0.f, 0.f, .4f, 0.f, 0.f, 0, 0.f);
    if (!mcts_configure(engine, sims, 1, .1f)) {
        mcts_destroy(engine);
        return -1;
    }
    mcts_set_total_attack_credit(engine, 1);
    mcts_set_root(engine, 0, board, pieces[0], pieces[1], pieces + 2, 5,
                  bank, combo, rng, bag, bag_count, NULL, NULL, NULL, 0);
    MTree* tree = engine->trees;
    MNode* root = tree->root;
    const MConfig* cfg = &engine->cfg;
    int identity[MCAP] = {0};
    float logits[MAX_LPR][MCAP] = {{0}};
    float values[MAX_LPR] = {0};
    mcts_enumerate(root, cfg);
    int root_slots = root_logits(root, moves, prior, count, identity, logits[0]);
    if (!root_slots) {
        mcts_destroy(engine);
        return -2;
    }
    tree->alive = true;
    values[0] = constant_value + value_offset
                - center_leaves * w_b2b * b2b_phi(bank);
    mcts_apply_roots(engine, logits[0], values, logits[0], 0);
    while (tree->completed < sims && !tree->error) {
        int was = tree->completed;
        mcts_collect_round(tree, cfg);
        for (int p = 0; p < tree->n_pending; p++) {
            MNode* leaf = tree->pending[p];
            child_logits(leaf, cfg, logits[p]);
            values[p] = constant_value + value_offset
                        - center_leaves * w_b2b * b2b_phi(leaf->st.b2b);
        }
        mcts_apply_leaves(engine, logits[0], values);
        if (tree->completed <= was) {
            mcts_destroy(engine);
            return -3;
        }
    }
    if (tree->error) {
        mcts_destroy(engine);
        return -4;
    }
    mtree_refresh_values(tree, cfg);
    uint8_t eligible[MCAP];
    mcts_gate(root, cfg, eligible);
    int winner = -1, nonsaturated = 0, terminals = 0;
    for (int p = 0; p < tree->pool_used; p++) {
        const MNode* node = &tree->pool[p];
        nonsaturated += !node->terminal && node->st.b2b < B2B_POTENTIAL_CAP;
        terminals += node->terminal;
    }
    for (int k = 0; k < root->n_legal; k++) {
        int slot = root->legal[k];
        if (eligible[slot] &&
            (winner < 0 || root->N[slot] > root->N[winner] ||
             (root->N[slot] == root->N[winner] &&
              root_preferred(root, slot, winner)))) {
            winner = slot;
        }
        if (root->N[slot] <= 0) continue;
        DepthMix empirical = {0}, refreshed = {0};
        const MNode* child = root->child[slot];
        depth_mix(child, cfg, 1, root->N[slot], 1, false, &empirical);
        depth_mix(child, cfg, 1, root->N[slot], 1, true, &refreshed);
        float* row = output + 10*identity[slot];
        row[0] = root->N[slot];
        row[1] = root->Q[slot];
        row[2] = mcts_continuation_q(root, cfg, slot);
        row[3] = empirical.depth;
        row[4] = refreshed.depth;
        row[5] = empirical.discount;
        row[6] = refreshed.discount;
        row[7] = empirical.terminal;
        row[8] = refreshed.terminal;
        row[9] = eligible[slot];
    }
    metadata[0] = winner >= 0 ? identity[winner] : -1;
    metadata[1] = tree->completed;
    metadata[2] = tree->max_depth;
    metadata[3] = root_slots;
    metadata[4] = nonsaturated;
    metadata[5] = terminals;
    mcts_destroy(engine);
    return winner >= 0;
}
