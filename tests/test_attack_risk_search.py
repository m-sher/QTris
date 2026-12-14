import subprocess
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from test_mcts_break_credit import _legal_desc, _position_with_break_and_maintain
from test_mcts_rounds import _played_env
from TetrisEnv.Pieces import PieceType

from qtris.search.cmcts import CANDIDATE_CAPACITY as CAP
from qtris.search.cmcts import CMCTS
from qtris.search.cmcts import RISK_HORIZON as H
from qtris.search.placement_mcts import PlacementMCTS
from qtris.search.placement_search import descriptor_key_sequence
from qtris.training.attack_risk import attack_credit, attack_risk_config


def test_c_committed_statistics_gate_and_risk_independence(tmp_path):
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "mcts_invariants"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c99",
            "-fopenmp",
            str(root / "tests/mcts_invariants.c"),
            str(root / "tetrisenv/TetrisEnv/pathfinder.c"),
            str(root / "tetrisenv/TetrisEnv/hole_finder.c"),
            "-lm",
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)


@pytest.fixture(scope="module")
def position():
    return _position_with_break_and_maintain()


class ConstantNet:
    def __init__(self, favored=None):
        self.favored = favored

    def policy_attack_risk(self, inputs):
        n = int(inputs[0].shape[0])
        logits = np.full((n, CAP), -80, np.float32)
        logits[:, self.favored if self.favored is not None else 0] = 80
        risks = np.broadcast_to(
            np.linspace(0.05 / H, 0.05, H, dtype=np.float32), (n, CAP, H)
        )
        return tf.constant(logits), tf.zeros((n, 1)), tf.constant(risks)


@pytest.mark.parametrize(
    "bank,total,row_cost,clears,expected",
    [
        (3, False, 0, 4, 5),
        (3, True, 0, 4, 9),
        (54, True, 0, 4, 6),
        (3, True, 0.75, 4, 6),
        (3, True, 0.75, 0, 0),
    ],
)
def test_total_attack_backup_and_row_cost(bank, total, row_cost, clears, expected):
    env, _, quad, candidates = _position_with_break_and_maintain()
    slot = (
        quad
        if clears
        else next(s for s, (rows, _, _) in candidates.items() if not rows)
    )
    env._scorer._b2b = bank
    cfg = attack_risk_config(
        num_simulations=1,
        leaves_per_round=1,
        dirichlet_eps=0,
        total_attack_credit=total,
        row_cost=row_cost,
    )
    row = PlacementMCTS(ConstantNet(slot), cfg).search([env], 2.0, [0.0])[0]
    assert row["slot"] == slot
    assert row["v_search"] == pytest.approx(cfg.w_attack * expected / 2.0)
    played = env.step(descriptor_key_sequence(env, row["descriptor"]))
    assert not played.is_last()
    assert played.reward["clear"] == clears
    assert played.reward["attack"] == (5 if clears else 0)
    assert env._scorer._b2b == bank + bool(clears)


@pytest.mark.parametrize("row_cost", [-1, float("nan"), float("inf")])
def test_row_cost_rejects_invalid_values(row_cost):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        CMCTS(1, risk_gate=True, total_attack_credit=True, row_cost=row_cost)


def test_row_cost_requires_total_attack_credit():
    with pytest.raises(ValueError, match="requires total attack credit"):
        CMCTS(1, risk_gate=True, row_cost=1)


def test_pc_prior_can_select_the_real_clear_without_changing_its_return():
    env = _played_env(7, moves=0)
    env._board[-1, 4:] = 1
    env._vis_board[:] = env._board
    env._active_piece = env._spawn_piece(PieceType.I)
    env._hold_piece = PieceType.O
    descriptors, legal = _legal_desc(env)
    pc = next(s for s in legal if tuple(descriptors[s]) == (0, 0, 0, 38, 0))
    setup = next(s for s in legal if tuple(descriptors[s][:3]) == (0, 0, 3))
    env._scorer._b2b = 3

    class ClosePrior:
        def policy_attack_risk(self, inputs):
            n = int(inputs[0].shape[0])
            logits = np.full((n, CAP), -80, np.float32)
            logits[:, setup] = 1
            logits[:, pc] = 0
            return tf.constant(logits), tf.zeros((n, 1)), tf.zeros((n, CAP, H))

    cfg = attack_risk_config(
        num_simulations=1, leaves_per_round=1, dirichlet_eps=0, total_attack_credit=True
    )
    original = PlacementMCTS(ClosePrior(), cfg).search([env], 1, 0)[0]
    assert original["slot"] == setup
    forced = PlacementMCTS(ConstantNet(pc), cfg).search([env], 1, 0)[0]
    cfg.pc_prior_bonus = 0.25
    biased = PlacementMCTS(ClosePrior(), cfg).search([env], 1, 0)[0]
    assert biased["slot"] == forced["slot"] == pc
    assert biased["v_search"] == forced["v_search"] == pytest.approx(10 * cfg.w_attack)
    played = env.step(descriptor_key_sequence(env, biased["descriptor"]))
    assert not played.is_last() and not env._board.any()
    assert played.reward["clear"] == 1
    assert played.reward["attack"] == 6
    assert env._scorer._b2b == 4


def test_gate_excludes_large_surge_under_noise_temperature_and_fallback(position):
    env, brk, _, _ = position
    for budget in (0, 17, 256):
        cfg = attack_risk_config(
            num_simulations=budget, leaves_per_round=8, dirichlet_eps=1
        )
        search = PlacementMCTS(ConstantNet(brk), cfg)
        row = search.search([env], 1, [1])[0]
        assert not row["break_mask"][row["slot"]]
        assert row["pi"][brk] == 0
        assert not row["gate_mask"][brk]
        assert row["visits"] == row["completed_simulations"] == budget
        assert row["pi"].sum() == pytest.approx(1)


def test_true_scorer_classifies_nonclear_setups_and_breaks(position):
    env, brk, keep, cands = position
    search = PlacementMCTS(ConstantNet(), attack_risk_config(num_simulations=0))
    row = search.search([env], 1, 0)[0]
    assert row["break_mask"][brk] and not row["break_mask"][keep]
    for slot, (clears, _attack, new_b2b) in cands.items():
        if clears == 0:
            assert row["gate_mask"][slot]
        assert row["break_mask"][slot] == (clears > 0 and new_b2b == -1)


def test_collision_budget_and_terminal_only_rounds(position):
    env, _, _, _ = position
    for max_holes in (-1, 0):
        engine = CMCTS(
            1,
            num_simulations=257,
            leaves_per_round=8,
            max_holes=max_holes,
            w_attack=0,
            w_death=0,
        )
        try:
            engine.set_root(0, env)
            n, _ = engine.collect_roots()
            logits = np.full((n, CAP), -80, np.float32)
            logits[:, 0] = 80
            engine.apply_roots(
                logits, np.zeros(n, np.float32), np.zeros_like(logits), 0
            )
            rounds = 0
            while engine.progress()[0, 0] < 257:
                n, _ = engine.collect_leaves()
                logits = np.full((n, CAP), -80, np.float32)
                logits[:, 0] = 80
                engine.apply_leaves(logits, np.zeros(n, np.float32))
                rounds += 1
                assert rounds <= 257
            assert engine.result()[1].sum() == 257
        finally:
            engine.destroy()


def test_delayed_risk_can_authorize_a_break(position):
    env, brk, _, _ = position

    class ThreatNet(ConstantNet):
        def policy_attack_risk(self, inputs):
            logits, value, _ = super().policy_attack_risk(inputs)
            n = int(inputs[0].shape[0])
            curves = np.zeros((n, CAP, H), np.float32)
            curves[:, :, 11:] = 0.30
            curves[:, brk, 11:] = 0.20
            return logits, value, tf.constant(curves)

    result = PlacementMCTS(
        ThreatNet(brk), attack_risk_config(num_simulations=0)
    ).search([env], 1, 0)[0]
    assert result["slot"] == brk
    assert result["risk_curve"][0] == 0
    assert result["risk_best_keep"] > result["risk_chosen"]


@pytest.mark.parametrize("keep_risk,break_risk", [(0.30, 0.299), (1.0, 0.999)])
def test_rescue_needs_no_absolute_risk_margin(position, keep_risk, break_risk):
    env, brk, _, _ = position

    class ThreatNet(ConstantNet):
        def policy_attack_risk(self, inputs):
            logits, value, _ = super().policy_attack_risk(inputs)
            curves = np.zeros((inputs[0].shape[0], CAP, H), np.float32)
            curves[:, :, 11:] = keep_risk
            curves[:, brk, 11:] = break_risk
            return logits, value, tf.constant(curves)

    row = PlacementMCTS(ThreatNet(brk), attack_risk_config(num_simulations=0)).search(
        [env], 1, 0
    )[0]
    assert row["slot"] == brk
    assert row["risk_chosen"] == pytest.approx(break_risk)
    assert row["risk_curve"][0] == 0


@pytest.mark.parametrize("budget", [1, 256])
def test_search_visits_do_not_reduce_action_risk(position, budget):
    env, _, keep, _ = position
    row = PlacementMCTS(
        ConstantNet(keep),
        attack_risk_config(num_simulations=budget, leaves_per_round=8, dirichlet_eps=0),
    ).search([env], 1, 0)[0]
    assert row["visits"] == budget
    np.testing.assert_array_equal(
        row["risk_curve"], row["risk_prediction"][row["slot"]]
    )


@pytest.mark.parametrize("combo", [-1, 0, 2, 6])
def test_recovery_credit_matches_real_search_and_scorer(position, combo):
    from TetrisEnv.CB2BSearch import CB2BSearch

    env, brk, _, _ = position
    previous = env._scorer._b2b, env._scorer._combo
    env._scorer._b2b, env._scorer._combo = -1, combo
    engine = CMCTS(1, num_simulations=1, leaves_per_round=1, risk_gate=True)
    try:
        engine.set_root(0, env)
        n, _ = engine.collect_roots()
        logits = np.full((n, CAP), -80, np.float32)
        logits[:, brk] = 80
        engine.apply_roots(
            logits,
            np.zeros(n, np.float32),
            np.zeros_like(logits),
            0,
            np.zeros((n, CAP, H), np.float32),
        )
        n, _ = engine.collect_leaves()
        engine.apply_leaves(
            np.zeros((n, CAP), np.float32),
            np.zeros(n, np.float32),
            np.zeros((n, CAP, H), np.float32),
        )
        _, counts, descriptors, _, values = engine.result()
        assert counts[0, brk] == 1
        hold, rot, col, landing, spin = map(int, descriptors[0, brk])
        piece = (
            (env._hold_piece if env._hold_piece.value else env._queue[0])
            if hold
            else env._active_piece.piece_type
        )
        _, clears, attack, bank, post_combo = CB2BSearch().lock_score(
            env._board, piece.value, rot, col, landing, spin, -1, combo
        )
        assert clears > 0 and bank == -1
        expected = attack_credit(attack, -1, combo, bank, post_combo)
        assert values[0] == pytest.approx(expected)
        if combo >= 2:
            assert expected > 0
    finally:
        engine.destroy()
        env._scorer._b2b, env._scorer._combo = previous


def test_known_immediate_death_overrides_fresh_risk_prior(position):
    env, _, _, cands = position
    previous = list(env._garbage_queue)
    try:
        env._garbage_queue = [(40, 3, 1)]
        result = PlacementMCTS(
            ConstantNet(), attack_risk_config(num_simulations=0)
        ).search([env], 1, 0)[0]
        for slot, (clears, _, _) in cands.items():
            if not clears:
                assert not result["gate_mask"][slot]
        assert cands[result["slot"]][0] > 0
    finally:
        env._garbage_queue = previous


def test_plain_clears_do_not_break_an_inactive_bank(position):
    env, brk, _, _ = position
    previous = env._scorer._b2b
    try:
        env._scorer._b2b = -1
        result = PlacementMCTS(
            ConstantNet(brk), attack_risk_config(num_simulations=0)
        ).search([env], 1, 0)[0]
        assert not result["break_mask"][brk]
        assert result["gate_mask"][brk]
        assert result["slot"] == brk
    finally:
        env._scorer._b2b = previous


@pytest.mark.parametrize("risk24", [0.09, 0.11, 0.25])
def test_preserving_alternatives_fill_batches_above_risk_threshold(risk24):
    class VariedRiskNet:
        calls = 0

        def policy_attack_risk(self, inputs):
            self.calls += 1
            n = inputs[0].shape[0]
            curve = (risk24 + np.arange(CAP)[:, None] * 0.0001) * np.linspace(
                1 / H, 1, H
            )
            return (
                tf.zeros((n, CAP)),
                tf.zeros((n, 1)),
                tf.constant(np.broadcast_to(curve, (n, CAP, H)), tf.float32),
            )

    env = _played_env(7)
    net = VariedRiskNet()
    search = PlacementMCTS(
        net,
        attack_risk_config(num_simulations=256, leaves_per_round=8, dirichlet_eps=0),
    )
    rows = search.search([env] * 16, 1, 1)
    stats = search.last_stats
    assert net.calls == stats["inference_calls"]
    assert stats["inference_calls"] <= 40
    assert stats["inference_rows"] / stats["inference_capacity"] > 0.8
    assert stats["inference_seconds"] <= stats["seconds"]
    for row in rows:
        assert row["completed_simulations"] == row["visits"] == 256
        assert not row["break_mask"][row["slot"]]
        assert row["gate_mask"][row["slot"]]
        assert not row["pi"][~row["gate_mask"]].any()
        if risk24 <= 0.10:
            assert row["counts"][row["break_mask"]].sum() == 0
