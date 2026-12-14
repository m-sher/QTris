from dataclasses import dataclass
from hashlib import sha256
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from qtris.data.garbage import resolve_traces


def save_trace(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values)
    return path


def test_direct_traces_win_on_mixed_roots_but_explicit_tier_overrides(tmp_path):
    second = save_trace(tmp_path / "b.npy", [3, 2])
    first = save_trace(tmp_path / "a.npy", [0, 1])
    child = save_trace(tmp_path / "20_hard" / "trace.npy", [5])
    bad = tmp_path / "99_irrelevant"
    bad.mkdir()
    (bad / "broken.npy").write_bytes(b"bad archive")
    (tmp_path / "folder.npy").mkdir()

    assert resolve_traces(tmp_path) == (first, second)
    assert resolve_traces(tmp_path, "20_hard") == (child,)


def test_uses_highest_nonempty_tier_without_opening_lower_tiers(tmp_path):
    save_trace(tmp_path / "empty.npy", [])
    save_trace(tmp_path / "99_recent" / "empty.npy", [])
    save_trace(tmp_path / "03_sims256" / "empty.npy", [])
    expected = save_trace(tmp_path / "03_sims256" / "ok.npy", [0])
    lower = tmp_path / "00_lower"
    lower.mkdir()
    (lower / "broken.npy").write_bytes(b"invalid")

    assert resolve_traces(tmp_path) == (expected,)


@pytest.mark.parametrize(
    "tier", ["missing", "empty", "file.npy", "../other", "a/b", "."]
)
def test_bad_explicit_tier_never_falls_back_to_direct_traces(tmp_path, tier):
    save_trace(tmp_path / "file.npy", [2])
    save_trace(tmp_path / "empty" / "trace.npy", [])

    with pytest.raises(ValueError) as exc:
        resolve_traces(tmp_path, tier)
    assert str(tmp_path) in str(exc.value)
    assert tier in str(exc.value)


@pytest.mark.parametrize(
    "values",
    [
        np.array(1),
        np.empty((0, 2)),
        np.array([[1, 2]]),
        np.array(["1", "2"]),
        np.array([1 + 2j]),
        np.array([np.nan]),
        np.array([np.inf]),
    ],
)
def test_malformed_selected_trace_fails_with_its_path(tmp_path, values):
    bad = save_trace(tmp_path / "bad.npy", values)
    save_trace(tmp_path / "good.npy", [2])
    save_trace(tmp_path / "tier" / "trace.npy", [3])

    with pytest.raises(ValueError) as exc:
        resolve_traces(tmp_path)
    assert str(bad) in str(exc.value)


def test_invalid_numpy_file_and_empty_library_report_location(tmp_path):
    save_trace(tmp_path / "empty.npy", [])
    with pytest.raises(ValueError, match="No nonempty attack traces"):
        resolve_traces(tmp_path)

    bad = tmp_path / "bad.npy"
    bad.write_bytes(b"not numpy data")
    with pytest.raises(ValueError) as exc:
        resolve_traces(tmp_path)
    assert str(bad) in str(exc.value)


@dataclass
class NativeProfile:
    four_wide: bool = False
    num_simulations: int = 0
    leaves_per_round: int = 8


def test_solo_demo_consumers_preserve_sorted_inputs_and_seeded_choices(
    tmp_path, monkeypatch
):
    from qtris.demo import placement, survival_first

    streams = (
        np.array([0.25, 1.75, 2.5], dtype=np.float32),
        np.array([3, 4], dtype=np.int16),
    )
    save_trace(tmp_path / "z.npy", streams[1])
    save_trace(tmp_path / "empty.npy", [])
    save_trace(tmp_path / "a.npy", streams[0])
    save_trace(tmp_path / "99_tier" / "trace.npy", [5])
    args = SimpleNamespace(
        checkpoint=tmp_path / "checkpoint",
        num_simulations=0,
        leaves_per_round=None,
        four_wide=False,
        garbage_traces=tmp_path,
        trace_tier=None,
        garbage_chance=0.15,
        max_game_steps=8,
        seed=17,
    )

    def make_game(env, py_env, *unused):
        for current, expected in zip(py_env._garbage_traces, streams, strict=True):
            np.testing.assert_array_equal(current, expected)
            assert current.dtype == expected.dtype
        env.reset()
        random = Random(args.seed + 1)
        selected = random.randrange(len(streams))
        offset = random.randrange(len(streams[selected]))
        np.testing.assert_array_equal(py_env._garbage_trace, streams[selected])
        assert py_env._garbage_trace_pos == offset
        return game

    game = object()

    def run_live(title, size, open_game, *, overrides):
        with open_game(overrides) as live:
            assert live is game

    monkeypatch.setattr(placement, "resolve_placement_path", lambda path: path)
    monkeypatch.setattr(
        placement,
        "load_placement_checkpoint",
        lambda *args, **kwargs: (object(), NativeProfile(), 1.0),
    )
    monkeypatch.setattr(placement, "TFPyEnvironment", lambda env: env)
    monkeypatch.setattr(placement, "_make_game", make_game)
    monkeypatch.setattr(placement, "run_live", run_live)
    placement.main(args)

    law = survival_first._pressure_law(args)
    paths = (tmp_path / "a.npy", tmp_path / "z.npy")
    assert law.traces == paths
    random = Random(f"qtris-pressure-v1/{args.seed}")
    selected = random.randrange(len(paths))
    offset = random.randrange(len(streams[selected]))
    rows = int(streams[selected][offset])
    events, source = law.events(args.seed, 1)
    assert events == ((((rows,) if rows else ()), random.randrange(10)),)
    assert source == sha256(paths[selected].read_bytes()).hexdigest()
