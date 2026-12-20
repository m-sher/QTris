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
    int clears;
    float raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain,
                                 &clears, NULL);
    assert(clears == 1);
    assert(raw == 7 && credit == 0 && state.b2b == -1);
    assert(garb_total(state.gq, state.gcnt) == 3);
    state = original;
    plain_desc[4] = SPIN_ALL_MINI;
    raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain,
                          NULL, NULL);
    assert(raw == 1 && credit == raw && state.b2b == 7);
    assert(garb_total(state.gq, state.gcnt) == 9);
    state = original;
    state.board[38] = 0;
    plain_desc[4] = 0;
    raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain,
                          NULL, NULL);
    assert(raw == 6 && credit == raw && state.b2b == 7);
    state = original;
    for (int r = 36; r < 40; r++) state.board[r] = 0x3fe;
    state.board[35] = 0x200;
    int tetris_desc[] = {0, 1, 0, 36, 0};
    raw = mcts_apply_step(&state, &cfg, tetris_desc, &terminal, &credit, &plain,
                          &clears, NULL);
    assert(clears == 4);
    assert(raw == 5 && credit == raw && state.b2b == 7);

    state = original;
    state.b2b = -1;
    state.combo = 2;
    raw = mcts_apply_step(&state, &cfg, plain_desc, &terminal, &credit, &plain,
                          NULL, NULL);
    assert(raw == 1 && credit == 1 && state.b2b == -1 && state.combo == 3);
    for (int combo = -1; combo <= 0; combo++) {
        state = original;
        state.b2b = -1;
        state.combo = combo;
        for (int r = 37; r < 40; r++) state.board[r] = 0x3fe;
        state.board[36] = 0x200;
        raw = mcts_apply_step(&state, &cfg, tetris_desc, &terminal, &credit, &plain,
                              NULL, NULL);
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

static void four_wide_perfect_clear_credit(void) {
    b2b_init_pieces();
    MConfig cfg = {.board_height = 40, .max_holes = -1, .four_wide = 1,
                   .risk_gate = 1, .max_len = 15, .pc_prior_bonus = 0.25f};
    MState start = {.active = PIECE_I, .hold = PIECE_O, .queue = {PIECE_T},
                    .qlen = 1, .b2b = 3, .combo = -1, .gcnt = 1};
    start.gq[0] = (GarbEntry){.rows = 8, .col = 4, .timer = 1};
    four_wide_normalize(start.board, BOARD_ROWS);
    int drop[] = {0, 0, 3, 38, SPIN_NONE};
    MState state = start;
    bool dead, plain;
    float credit;
    int clears, pc_rows;
    float attack = mcts_apply_step(&state, &cfg, drop, &dead, &credit, &plain,
                                   &clears, &pc_rows);
    assert(!dead && !plain && clears == 1 && pc_rows == 1);
    assert(attack == 6 && credit == 6 && state.b2b == 4 && state.combo == 0);
    assert(garb_total(state.gq, state.gcnt) == 2);
    assert(memcmp(state.board, start.board, sizeof(state.board)) == 0);

    MRisk risk = {0};
    MNode root = {.st = start, .risk = &risk};
    assert(mcts_enumerate(&root, &cfg));
    for (int i = 0; i < root.n_legal; i++) {
        int slot = root.legal[i];
        if (memcmp(root.desc[slot], drop, sizeof(drop)) != 0) continue;
        assert(!risk.breaks[slot] && risk.pc_surplus[slot] == 8.0f);
        return;
    }
    assert(false);
}

static void pc_prior_surplus_uses_real_clear_and_survival(void) {
    b2b_init_pieces();
    MRisk risk = {0};
    MNode node = {.risk = &risk};
    node.st = (MState){.active = PIECE_I, .hold = PIECE_O, .queue = {PIECE_T},
                       .qlen = 1, .b2b = 3, .combo = -1};
    node.st.board[39] = 0x3f0;
    MConfig cfg = {.board_height = 40, .max_holes = 50, .max_len = 15,
                   .risk_gate = 1, .pc_prior_bonus = 0.25f};
    int pc = -1, setup = -1;
    assert(mcts_enumerate(&node, &cfg));
    for (int k = 0; k < node.n_legal; k++) {
        int slot = node.legal[k];
        const int* desc = node.desc[slot];
        if (desc[0] || desc[1]) continue;
        if (desc[2] == 0 && desc[3] == 38) pc = slot;
        if (desc[2] == 3 && desc[3] == 37) setup = slot;
    }
    assert(pc >= 0 && setup >= 0);
    assert(risk.pc_surplus[pc] == 8.0f && risk.pc_surplus[setup] == 0.0f);
    float logits[MCAP] = {0};
    mcts_policy_prior(&node, logits, &cfg);
    assert(fabsf(logf(node.prior[pc] / node.prior[setup]) - 2.0f) < 1e-6f);

    node.st.board[38] = 0x200;
    assert(mcts_enumerate(&node, &cfg));
    for (int k = 0; k < node.n_legal; k++)
        assert(risk.pc_surplus[node.legal[k]] == 0.0f);
    node.st.board[38] = 0;
    node.st.gcnt = 1;
    node.st.gq[0] = (GarbEntry){.rows = 46, .col = 3, .timer = 0};
    cfg.auto_push_garbage = 1;
    assert(mcts_enumerate(&node, &cfg));
    assert(risk.immediate_death[pc] && risk.pc_surplus[pc] == 0.0f);
}

static void total_attack_ledger(void) {
    assert(mcts_total_attack(0, 20, 20, false) == 0);
    assert(mcts_total_attack(5, 3, 4, false) == 9);
    assert(mcts_total_attack(3, 54, 55, false) == 4);
    assert(mcts_total_attack(55, 54, -1, false) == 1);
    assert(mcts_total_attack(3, 54, 55, true) == -51);
    assert(mcts_total_attack(55, 54, -1, true) == 1);
}

static void root_halving_preserves_admission_and_committed_visits(void) {
    MRisk risk = {0};
    MNode root = {.n_legal = 6, .legal = {0, 1, 2, 3, 4, 5}, .risk = &risk};
    MTree* tree = calloc(1, sizeof(MTree));
    MConfig cfg = {.root_halving = 4, .simulation_budget = 24,
                   .risk_gate = 1, .risk_threshold = .10f};
    tree->root = &root;
    for (int slot = 0; slot < 6; slot++) root.prior[slot] = 6 - slot;
    for (int slot = 1; slot < 6; slot++) tree->root_admitted[slot] = 1;
    risk.immediate_death[1] = true;
    assert(mcts_start_root_focus(tree, &cfg));
    assert(tree->focus_count == 4 && tree->focus_quota == 2);
    assert(mcts_focus_select(tree, &cfg) == 2);
    root.virtual_visits[2] = 1;
    assert(mcts_focus_select(tree, &cfg) == 3);
    assert(mcts_prepare_root_focus(tree, &cfg));
    assert(tree->focus_count == 4);
    root.virtual_visits[2] = 0;
    for (int slot = 2; slot < 6; slot++) root.N[slot] = 2;
    root.Q[2] = .1f; root.Q[3] = .9f; root.Q[4] = .7f; root.Q[5] = .2f;
    assert(mcts_focus_select(tree, &cfg) < 0);
    assert(mcts_prepare_root_focus(tree, &cfg));
    assert(tree->focus_count == 2 && tree->focus_quota == 6);
    assert(tree->focused[0] == 3 && tree->focused[1] == 4);
    uint8_t allowed[MCAP];
    mcts_root_gate(tree, &cfg, allowed);
    assert(allowed[3] && !allowed[4]);
    risk.sum[3][RISK_HORIZON - 1] = 2;
    mcts_root_gate(tree, &cfg, allowed);
    assert(!allowed[0] && !allowed[3] && allowed[4]);
    risk.immediate_death[3] = true;
    assert(mcts_prepare_root_focus(tree, &cfg));
    assert(tree->focus_count == 1 && mcts_focus_select(tree, &cfg) == 4);
    free(tree);
}

extern int count_enclosed_holes(const uint16_t* board_rows, int board_height);

static void enclosed_hole_cutoff(void) {
    uint16_t board[MBH] = {0};
    uint32_t state = 1234;
    for (int i = 0; i < 500; i++) {
        int height = 1 + i % MBH;
        int top = (i / MBH) % (height + 1);
        for (int r = 0; r < height; r++) {
            state = 1664525u * state + 1013904223u;
            board[r] = r < top ? 0 : ((state >> 12) & 1023);
        }
        int exact = count_enclosed_holes(board, height);
        assert(count_board_enclosed_cells(board, height, mcts_first_filled(board, height)) == exact);
        int limits[] = {-1, 0, exact - 1, exact, 50};
        for (int j = 0; j < 5; j++)
            assert(mcts_exceeds_holes(board, height, limits[j]) ==
                   (limits[j] >= 0 && exact > limits[j]));
    }
}

static void complete_root_t_spin_without_replacing_legacy_slots(void) {
    MConfig cfg = {.board_height = MBH, .queue_size = 5, .max_holes = 50,
                   .max_len = LOCK_MAX_KEYS, .risk_gate = 1};
    MNode root = {.st = {.active = PIECE_O, .hold = PIECE_T, .b2b = 6, .combo = 0,
                        .queue = {PIECE_I, PIECE_T, PIECE_L, PIECE_J, PIECE_S},
                        .qlen = 5}};
    root.st.board[37] = 655;
    root.st.board[38] = 911;
    root.st.board[39] = 1007;
    MRisk risk = {0};
    root.risk = &risk;
    const int wanted[] = {1, 1, 4, 37, SPIN_T_MINI};
    b2b_init_pieces();
    assert(mcts_enumerate(&root, &cfg));
    int legacy_count = root.n_legal;
    for (int i = 0; i < legacy_count; i++)
        assert(memcmp(root.desc[root.legal[i]], wanted, sizeof(wanted)) != 0);
    int legacy_slots[MCAP], legacy_descriptors[MCAP][5];
    memcpy(legacy_slots, root.legal, sizeof(legacy_slots));
    memcpy(legacy_descriptors, root.desc, sizeof(legacy_descriptors));
    mcts_complete_root_t_spins(&root, &cfg);
    assert(memcmp(root.legal, legacy_slots, legacy_count * sizeof(*legacy_slots)) == 0);
    for (int i = 0; i < legacy_count; i++) {
        int slot = root.legal[i];
        assert(memcmp(root.desc[slot], legacy_descriptors[slot], sizeof(wanted)) == 0);
    }
    int recovered = -1;
    for (int i = legacy_count; i < root.n_legal; i++) {
        int slot = root.legal[i];
        if (memcmp(root.desc[slot], wanted, sizeof(wanted)) == 0) recovered = slot;
    }
    assert(recovered >= MBRANCH && recovered < MCAP);
    assert(!root.risk->breaks[recovered] && !root.risk->immediate_death[recovered]);
    uint8_t eligible[MCAP];
    mcts_gate(&root, &cfg, eligible);
    assert(eligible[recovered]);
    MState after = root.st;
    bool dead, plain;
    int clears;
    float credit;
    float attack = mcts_apply_step(&after, &cfg, root.desc[recovered],
                                   &dead, &credit, &plain, &clears, NULL);
    assert(!dead && clears == 1 && attack == 1 && after.b2b == 7 && after.combo == 1);
    assert(mcts_total_attack(attack, root.st.b2b, after.b2b, dead) == 2);
    int completed_count = root.n_legal;
    mcts_complete_root_t_spins(&root, &cfg);
    assert(root.n_legal == completed_count);
}

int main(void) {
    four_wide_perfect_clear_credit();
    complete_root_t_spin_without_replacing_legacy_slots();
    root_halving_preserves_admission_and_committed_visits();
    enclosed_hole_cutoff();
    total_attack_ledger();
    pc_prior_surplus_uses_real_clear_and_survival();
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
