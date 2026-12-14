import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

SPEC = spec_from_file_location(
    "publish_leaderboard",
    Path(__file__).resolve().parents[1] / "scripts/publish_leaderboard.py",
)
publisher = module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)


def _row(gen, p1, p2, wins, draws, losses, ctx="pool"):
    return dict(gen=gen, p1=p1, p2=p2, wins=wins, draws=draws, losses=losses, ctx=ctx)


def _fit(
    pool,
    rows=(),
    *,
    counts=None,
    gen=20,
    converged=True,
    trajectory=None,
    tail="",
):
    counts = {"learner": 0, "gen_0": 0, "gen_10": 0} if counts is None else counts
    if trajectory is None:
        trajectory = [
            [g, 1540, 35]
            for g in sorted({row["gen"] for row in rows if row["gen"] <= gen})
        ]
    book = {
        "fitted_at_gen": gen,
        "converged": converged,
        "learner": "learner",
        "anchor": "gen_0",
        "init": 1500,
        "ratings": {
            pid: {
                "rating": {"learner": 1540, "gen_0": 1500, "gen_10": 1580}[pid],
                "sigma": 0 if pid == "gen_0" else 35,
                "games": total,
            }
            for pid, total in counts.items()
        },
        "trajectory": trajectory,
    }
    (pool / "ratings.json").write_text(json.dumps(book))
    log = pool / "games.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows) + tail)
    return log


def test_fitted_prefix_and_outcomes_from_both_sides(tmp_path):
    legacy_row = _row(2, "learner", "gen_10", 2, 1, 1)
    del legacy_row["ctx"]
    rows = [
        legacy_row,
        _row(4, "gen_0", "learner", 1, 2, 3, "eval"),
        _row(11, "learner", "gen_0", 0, 2, 0),
        _row(21, "learner", "gen_20", 0, 1, 0),
    ]
    log = _fit(
        tmp_path,
        rows,
        counts={"learner": 12, "gen_0": 8, "gen_10": 4},
        tail='{"gen":22',
    )
    source = log.read_bytes()
    os.utime(tmp_path / "ratings.json", (1_700_000_000,) * 2)
    payload = publisher.build_payload(tmp_path)
    players = {row["id"]: row for row in payload["entries"]}
    assert payload["fit_at"] == "2023-11-14T22:13:20+00:00"
    assert payload["updated_at"] != payload["fit_at"]
    assert payload["fit_status"] == "trainer_converged"
    assert [p[0] for p in payload["trajectory"]] == [2, 4, 11]
    assert players["learner"]["outcomes"] == {"pool": [2, 3, 1], "eval": [3, 2, 1]}
    assert players["gen_0"]["outcomes"] == {"pool": [0, 2, 0], "eval": [1, 2, 3]}
    assert players["gen_10"]["outcomes"] == {"pool": [1, 1, 2], "eval": [0, 0, 0]}
    assert not players["gen_10"]["present"]
    assert payload["best_pool"] is None
    assert log.read_bytes() == source


def test_failed_mismatched_and_torn_fitted_history(tmp_path):
    rows = [_row(2, "learner", "gen_0", 3, 0, 0)]
    counts = {"learner": 3, "gen_0": 3, "gen_10": 0}
    _fit(tmp_path, rows, counts=counts, converged=False)
    assert publisher.build_payload(tmp_path) is None
    _fit(tmp_path, rows, counts={"learner": 3, "gen_0": 0, "gen_10": 3})
    assert publisher.build_payload(tmp_path) is None
    _fit(tmp_path, rows, counts=counts, tail="{bad}\n")
    assert publisher.build_payload(tmp_path) is None
    log = _fit(tmp_path, rows, counts=counts)
    log.write_bytes(log.read_bytes().rstrip(b"\n"))
    source = log.read_bytes()
    assert publisher.build_payload(tmp_path) is None
    assert log.read_bytes() == source


def test_sparse_history_and_active_prior(tmp_path):
    log = _fit(tmp_path, tail='{"gen":21')
    (tmp_path / "gen_10.index").touch()
    payload = publisher.build_payload(tmp_path)
    assert payload["trajectory"] == []
    assert payload["best_pool"] == 1580
    players = {row["id"]: row for row in payload["entries"]}
    assert players["gen_10"]["present"]
    assert players["gen_10"]["games"] == 0
    assert players["gen_10"]["outcomes"] == {"pool": [0, 0, 0], "eval": [0, 0, 0]}
    log.unlink()
    assert publisher.build_payload(tmp_path) is not None


def test_trajectory_tail_preserves_generation_values_and_updates_digest(tmp_path):
    generations = list(range(7, 1008, 5))
    rows = [_row(gen, "learner", "gen_0", 0, 1, 0) for gen in generations]
    counts = {"learner": len(rows), "gen_0": len(rows), "gen_10": 0}
    _fit(tmp_path, rows, counts=counts, gen=generations[-1])
    payload = publisher.build_payload(tmp_path)
    assert [p[0] for p in payload["trajectory"]] == generations[-200:]
    heartbeat = dict(payload, updated_at="2025-01-01T00:00:00Z")
    assert publisher._digest(payload) == publisher._digest(heartbeat)
    rows[-1]["draws"], rows[-1]["wins"] = 0, 1
    _fit(tmp_path, rows, counts=counts, gen=generations[-1])
    assert publisher._digest(payload) != publisher._digest(
        publisher.build_payload(tmp_path)
    )


def test_atomic_fit_replaced_while_reading_log(tmp_path, monkeypatch):
    rows = [_row(2, "learner", "gen_0", 3, 0, 0)]
    _fit(tmp_path, rows, counts={"learner": 3, "gen_0": 3})
    real_read = publisher._log_outcomes

    def replace_fit(*args):
        result = real_read(*args)
        fit = tmp_path / "ratings.json"
        replacement = fit.with_suffix(".tmp")
        replacement.write_bytes(fit.read_bytes())
        replacement.replace(fit)
        return result

    monkeypatch.setattr(publisher, "_log_outcomes", replace_fit)
    assert publisher.build_payload(tmp_path) is None
