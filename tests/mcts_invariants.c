#include <assert.h>
#include "../tetrisenv/TetrisEnv/b2b_search.c"

static void real_statistics(void) {
    MNode node = {0};
    MTree* tree = calloc(1, sizeof(MTree));
    MConfig cfg = {.gamma = 1};
    tree->qmin = 1e30f; tree->qmax = -1e30f;
    PathEntry path[] = {{&node, 0}};
    for (int k = 0; k < 8; k++) mtree_apply_vloss(path, 1, 1);
    assert(node.N[0] == 0 && node.virtual_visits[0] == 8);
    for (int k = 0; k < 8; k++) {
        mtree_revert_vloss(path, 1, 1);
        mtree_backup(tree, &cfg, path, 1, 0.2f);
        assert(fabsf(node.Q[0] - 0.2f) < 1e-6f);
        assert(tree->qmin > 0.19999f && tree->qmax < 0.20001f);
    }
    assert(node.N[0] == 8 && node.virtual_visits[0] == 0);
    assert(tree->completed == 8);
    free(tree);
}

static void gate_boundaries(void) {
    MRisk risks = {0};
    MNode node = {.n_legal = 3, .legal = {0, 1, 2}, .risk = &risks};
    MConfig cfg = {.risk_gate = 1, .risk_threshold = .10f};
    uint8_t eligible[MCAP];
    risks.breaks[2] = true;
    risks.prediction[0][23] = .10f;
    risks.prediction[1][23] = .30f;
    risks.prediction[2][23] = .0f;
    node.prior[2] = 1;
    node.N[2] = 1000;
    node.W[2] = 1e6f;
    node.Q[2] = 1000;
    mcts_gate(&node, &cfg, eligible);
    assert(eligible[0] && !eligible[1] && !eligible[2]);
    assert(mcts_select(&node, &cfg, 0, 1000) == 0);
    node.N[2] = 0;
    risks.prediction[0][23] = .25f;
    risks.prediction[2][23] = .21f;
    mcts_gate(&node, &cfg, eligible);
    assert(!eligible[0] && eligible[2]);
    risks.prediction[2][23] = .20f;
    mcts_gate(&node, &cfg, eligible);
    assert(!eligible[0] && eligible[2]);
    risks.immediate_death[2] = true;
    mcts_gate(&node, &cfg, eligible);
    assert(eligible[0] && !eligible[2]);
    risks.immediate_death[2] = false;
    risks.breaks[0] = risks.breaks[1] = true;
    mcts_gate(&node, &cfg, eligible);
    assert(eligible[2]);
    risks.prediction[2][23] = .25f;
    mcts_gate(&node, &cfg, eligible);
    assert(eligible[0] && eligible[2]);
}

static void risk_independent_of_attack_backup(void) {
    MRisk a = {0}, b = {0}, c = {0};
    MNode root = {.risk = &a}, child = {.risk = &b};
    MNode leaf = {.risk = &c, .n_legal = 1, .legal = {0}};
    leaf.prior[0] = 1;
    root.child[0] = &child; child.child[0] = &leaf;
    MConfig cfg = {.gamma = .5f, .risk_gate = 1, .risk_threshold = .1f};
    MTree* tree = calloc(1, sizeof(MTree));
    PathEntry path[] = {{&root, 0}, {&child, 0}};
    for (int h = 0; h < RISK_HORIZON; h++) {
        a.prediction[0][h] = .02f * (h + 1);
        c.prediction[0][h] = .01f * (h + 1);
    }
    root.edge_reward[0] = root.edge_value[0] = .006f;
    child.edge_reward[0] = child.edge_value[0] = .012f;
    mtree_backup(tree, &cfg, path, 2, .04f);
    for (int h = 0; h < RISK_HORIZON; h++)
        assert(mcts_model_risk(&root, 0, h) == a.prediction[0][h]);
    assert(fabsf(mcts_action_risk(&root, 0, 23) - .22f) < 1e-6f);
    assert(fabsf(root.Q[0] - .022f) < 1e-6f);
    assert(fabsf(root.Wv[0] - .022f) < 1e-6f);
    b.immediate_death[0] = true;
    leaf.terminal = true;
    mtree_backup(tree, &cfg, path, 2, 0);
    for (int h = 0; h < RISK_HORIZON; h++) {
        assert(mcts_model_risk(&root, 0, h) == a.prediction[0][h]);
        assert(mcts_action_risk(&child, 0, h) == 1.0f);
    }
    free(tree);
}

static void admission_keeps_the_model_forecast(void) {
    MRisk risks = {0};
    MNode node = {.n_legal = 2, .legal = {0, 1}, .risk = &risks};
    MConfig cfg = {.risk_gate = 1, .risk_threshold = .10f};
    risks.prediction[0][23] = .5f;
    risks.prediction[1][23] = .4f;
    risks.breaks[1] = true;
    node.N[0] = 100;
    risks.sum[0][23] = 1;
    uint8_t eligible[MCAP];
    mcts_admit(&node, &cfg, eligible);
    assert(eligible[0] && eligible[1]);
    assert(mcts_model_risk(&node, 0, 23) == .5f);
    assert(mcts_action_risk(&node, 0, 23) == .01f);
}

static void search_admission_and_final_choice(void) {
    MRisk risks = {0};
    MNode node = {.n_legal = 3, .legal = {0, 1, 2}, .risk = &risks};
    MConfig cfg = {.risk_gate = 1, .risk_threshold = .10f,
                   .c_puct = 1.5f, .fpu = .4f};
    risks.prediction[0][23] = .15f;
    risks.prediction[1][23] = .1501f;
    risks.prediction[2][23] = .25f;
    risks.breaks[2] = true;
    node.prior[1] = 1;
    node.prior[2] = 1000;
    uint8_t eligible[MCAP];
    mcts_gate(&node, &cfg, eligible);
    assert(eligible[0] && !eligible[1] && !eligible[2]);
    assert(mcts_select(&node, &cfg, 0, 0) == 2);
    risks.immediate_death[1] = true;
    assert(mcts_select(&node, &cfg, 0, 0) == 2);
    risks.prediction[2][23] = .1499f;
    mcts_gate(&node, &cfg, eligible);
    assert(!eligible[0] && !eligible[1] && eligible[2]);
    risks.prediction[2][23] = .09f;
    assert(mcts_select(&node, &cfg, 0, 0) == 2);
    mcts_gate(&node, &cfg, eligible);
    assert(!eligible[0] && !eligible[1] && eligible[2]);
}

static void immediate_survival_precedes_b2b(void) {
    MRisk risks = {0};
    MNode node = {.n_legal = 3, .legal = {0, 1, 2}, .risk = &risks};
    MConfig cfg = {.risk_gate = 1, .risk_threshold = .10f};
    risks.immediate_death[0] = risks.immediate_death[1] = true;
    risks.breaks[2] = true;
    risks.prediction[2][23] = 1.0f;
    uint8_t eligible[MCAP];
    mcts_gate(&node, &cfg, eligible);
    assert(!eligible[0] && !eligible[1] && eligible[2]);
    assert(mcts_select(&node, &cfg, 0, 0) == 2);
    risks.immediate_death[2] = true;
    mcts_gate(&node, &cfg, eligible);
    assert(eligible[0] && eligible[1]);
}

static void attack_credit_and_cancellation(void) {
    b2b_init_pieces();
    MConfig cfg = {.board_height = 40, .max_holes = -1, .risk_gate = 1};
    int plain_desc[] = {0, 0, 0, 38, 0};
    MState state = {.active = PIECE_I, .b2b = 6, .combo = -1, .qlen = 1,
                    .queue = {PIECE_I}, .gcnt = 1};
    state.gq[0] = (GarbEntry){.rows = 10, .col = 3, .timer = 1};
    state.board[39] = 0x3f0;
    state.board[38] = 0x200;
    MState original = state;
    bool terminal = false, plain = false;
    float credit = -1;
    float raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain);
    assert(raw == 7 && credit == 0 && state.b2b == -1);
    assert(garb_total(state.gq, state.gcnt) == 3);
    state = original;
    plain_desc[4] = SPIN_ALL_MINI;
    raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain);
    assert(raw == 1 && credit == raw && state.b2b == 7);
    assert(garb_total(state.gq, state.gcnt) == 9);
    state = original;
    state.board[38] = 0;
    plain_desc[4] = 0;
    raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain);
    assert(raw == 6 && credit == raw && state.b2b == 7);
    state = original;
    for (int r = 36; r < 40; r++) state.board[r] = 0x3fe;
    state.board[35] = 0x200;
    int tetris_desc[] = {0, 1, 0, 36, 0};
    raw = mcts_apply_step(&state, &cfg, tetris_desc, &terminal, &credit, &plain);
    assert(raw == 5 && credit == raw && state.b2b == 7);

    state = original;
    state.b2b = -1;
    state.combo = 2;
    raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain);
    assert(raw == 1 && credit == 1 && state.b2b == -1 && state.combo == 3);
    for (int combo = -1; combo <= 0; combo++) {
        state = original;
        state.b2b = -1;
        state.combo = combo;
        for (int r = 37; r < 40; r++) state.board[r] = 0x3fe;
        state.board[36] = 0x200;
        raw = mcts_apply_step(&state, &cfg, tetris_desc, &terminal, &credit, &plain);
        assert(raw == 2 && credit == (combo >= 0 ? 2 : 0));
        assert(state.b2b == -1 && state.combo == combo + 1);
    }
}

static void current_continuation_values(void) {
    MTree* trees = calloc(2, sizeof(MTree));
    MNode* nodes = calloc(7, sizeof(MNode));
    MRisk* risks = calloc(7, sizeof(MRisk));
    MConfig cfg = {.risk_gate = 1, .risk_threshold = .1f, .gamma = .5f};
    for (int i = 0; i < 7; i++) {
        nodes[i].risk = &risks[i];
        nodes[i].expanded = true;
    }
    trees[0].pool = nodes; trees[0].pool_used = 5;
    trees[1].pool = nodes + 5; trees[1].pool_used = 2;
    MNode* root = &nodes[0];
    root->value = 9;
    root->n_legal = 2; root->legal[1] = 1;
    root->child[0] = &nodes[1]; root->child[1] = &nodes[2];
    root->N[0] = 4; root->N[1] = 2;
    root->W[0] = 400; root->Q[0] = 100;
    root->Wv[0] = 17; risks[0].sum[0][23] = .8f;
    root->edge_reward[0] = .2f;
    root->virtual_visits[1] = 100;
    nodes[1].value = 100;
    nodes[1].n_legal = 2; nodes[1].legal[1] = 1;
    nodes[1].child[0] = &nodes[3]; nodes[1].child[1] = &nodes[4];
    nodes[1].N[0] = 3; nodes[1].N[1] = 1;
    nodes[2].value = .2f; nodes[3].value = 1; nodes[4].value = 3;
    mtree_refresh_values(&trees[0], &cfg);
    assert(fabsf(nodes[1].continuation_value - .75f) < 1e-6f);
    assert(fabsf(mcts_continuation_q(root, &cfg, 0) - .575f) < 1e-6f);
    assert(fabsf(root->continuation_value - 2.5f / 6) < 1e-6f);
    assert(root->N[0] == 4 && root->N[1] == 2 && root->virtual_visits[1] == 100);
    assert(root->Q[0] == 100 && root->W[0] == 400 && root->Wv[0] == 17);
    assert(risks[0].sum[0][23] == .8f);

    nodes[4].value = 5;
    mtree_refresh_values(&trees[0], &cfg);
    assert(fabsf(root->continuation_value - .5f) < 1e-6f);
    risks[0].breaks[1] = true;
    mtree_refresh_values(&trees[0], &cfg);
    assert(fabsf(root->continuation_value - .7f) < 1e-6f);

    MNode* other = &nodes[5];
    other->value = 8; other->n_legal = 1;
    other->child[0] = &nodes[6]; other->N[0] = 2;
    other->edge_reward[0] = .3f;
    nodes[6].terminal = true; nodes[6].expanded = false;
    risks[5].immediate_death[0] = true;
    mtree_refresh_values(&trees[1], &cfg);
    assert(fabsf(other->continuation_value - .3f) < 1e-6f);
    assert(nodes[6].continuation_value == 0);
    assert(fabsf(root->continuation_value - .7f) < 1e-6f);

    other->N[0] = 0; nodes[6].terminal = false; nodes[6].awaiting_eval = true;
    risks[5].immediate_death[0] = false;
    other->virtual_visits[0] = 8;
    mtree_refresh_values(&trees[1], &cfg);
    assert(other->continuation_value == other->value);
    cfg.risk_gate = 0;
    other->value = 99;
    mtree_refresh_values(&trees[1], &cfg);
    assert(other->continuation_value == 8);
    free(risks); free(nodes); free(trees);
}

static void continuation_selection_preserves_empirical_statistics(void) {
    MNode root = {.n_legal = 2, .legal = {0, 1}};
    MRisk risk = {0};
    root.risk = &risk;
    MNode children[2] = {{.continuation_value = 1}, {.continuation_value = 4}};
    root.child[0] = &children[0]; root.child[1] = &children[1];
    root.N[0] = root.N[1] = 1;
    root.Q[0] = 9; root.Q[1] = 2;
    MConfig cfg = {.risk_gate = 1, .risk_threshold = .1f, .gamma = 1,
                   .q_norm = 1};
    assert(mcts_select(&root, &cfg, 0, 1) == 1);
    assert(root.Q[0] == 9 && root.Q[1] == 2);
    cfg.risk_gate = 0;
    assert(mcts_select(&root, &cfg, 0, 1) == 0);
}

int main(void) {
    current_continuation_values();
    continuation_selection_preserves_empirical_statistics();
    real_statistics();
    gate_boundaries();
    search_admission_and_final_choice();
    immediate_survival_precedes_b2b();
    admission_keeps_the_model_forecast();
    risk_independent_of_attack_backup();
    attack_credit_and_cancellation();
    return 0;
}
