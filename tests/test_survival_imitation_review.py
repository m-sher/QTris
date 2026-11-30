import pytest

from qtris.survival.controller import Controller
from qtris.survival.imitation_review import (
    _continuation_gate,
    _episode_metrics,
    review_imitation,
)


def test_review_rejects_duplicate_and_training_generator_states():
    period = 2**31 - 2
    with pytest.raises(ValueError, match="distinct native generator states"):
        review_imitation(None, seeds=[0, period], locks=2, training_seeds=[])
    with pytest.raises(ValueError, match="held out from training"):
        review_imitation(None, seeds=[period], locks=2, training_seeds=[0])


def test_review_plays_each_policy_from_reset_and_records_common_prefix():
    report = review_imitation(Controller(), seeds=[8], locks=2, training_seeds=[7])
    (pair,) = report["pairs"]
    assert pair["seed"] == 8 and pair["common_prefix_locks"] == 2
    for name in ("imitation", "fallback"):
        row = pair[name]
        assert row["completed_cap"] and row["bank_path"] == [-1, -1]
        assert row["common_prefix_productive_app"] == row["productive_app"] == 0
        assert row["decisions"] == 2 and row["latency_ms"]["max"] <= 100
        assert report["aggregate"][name]["common_prefix_productive_app"] == 0
    assert not report["continuation_gate"]["passed"]
    assert not report["strength_gate"]["passed"]


def test_fatal_lock_does_not_count_as_survival_to_activation():
    row = dict(
        bank_path=[-1, 0],
        locks=2,
        own_death=True,
        coverage_failures=0,
        breaks=0,
        paid_setup_combos=0,
        productive_app=0,
        last_half_app=0,
        inference_attempts=0,
        neural_decisions=0,
        reasons={},
    )
    _episode_metrics(row, [5.0, 6.0], 2)
    assert not row["completed_cap"] and row["first_activation_lock"] is None
    assert row["final_bank"] == 0 and row["bank_increments_after_activation"] == 0


def test_gate_accepts_pooled_parity_with_live_inference_and_reports_regression():
    control = dict(
        capped_locks=20,
        own_deaths=1,
        games_activated=2,
        games_with_bank_growth=1,
        breaks=0,
        deadline_misses=0,
        deadline_fallbacks=0,
        coverage_failures=0,
        incomplete_candidate_decisions=0,
        failed_inference_attempts=0,
        games_using_inference=0,
    )
    trial = dict(control, games_using_inference=2)
    pairs = [
        dict(
            seed=5,
            imitation=dict(locks=8, own_death=True),
            fallback=dict(locks=12, own_death=False),
        ),
        dict(
            seed=6,
            imitation=dict(locks=12, own_death=False),
            fallback=dict(locks=8, own_death=True),
        ),
    ]
    gate = _continuation_gate(trial, control, pairs)
    assert gate["passed"] and gate["earlier_stop_seeds"] == [5]
    assert not _continuation_gate(dict(trial, games_using_inference=1), control, pairs)[
        "passed"
    ]
    assert not _continuation_gate(
        dict(trial, games_with_bank_growth=0), control, pairs
    )["passed"]
    for field in (
        "incomplete_candidate_decisions",
        "failed_inference_attempts",
        "deadline_fallbacks",
    ):
        assert not _continuation_gate(dict(trial, **{field: 1}), control, pairs)[
            "passed"
        ]
