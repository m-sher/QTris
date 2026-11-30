from copy import deepcopy
import gzip
import json

import pytest

from qtris.demo.replay_archive import BUNDLED, archive_evaluation, load_catalog


def test_evaluation_preserves_exact_inputs_and_rejects_invalid_records(tmp_path):
    with gzip.open(BUNDLED / "69a9dd2977dc1aeb3d8e6494.json.gz", "rt") as handle:
        witness = json.load(handle)
    trace = []
    for before, after in zip(witness["frames"], witness["frames"][1:]):
        board = [0] * 16 + [
            sum(1 << col for col, value in enumerate(row) if value != "0")
            for row in after["rows"]
        ]
        trace.append(
            dict(
                keys=after["keys"],
                board=board,
                pieces_before=before["pieces"],
                pieces_after=after["pieces"],
                effect=[
                    after["bank"],
                    after["combo"],
                    after["lines"],
                    after["last_attack"],
                    0,
                ],
            )
        )
    game = dict(
        seed=witness["seed"],
        trajectory=trace,
        locks=100,
        died=False,
        counts=dict(attack=92, breaks=0),
        payable=30,
    )
    options = dict(
        title="Known-stream",
        cap=100,
        source="test",
        category="offline",
        directory=tmp_path,
    )
    damaged = deepcopy(game)
    damaged["trajectory"][-1]["board"][-1] ^= 1
    with pytest.raises(ValueError, match="lock 100"):
        archive_evaluation([damaged], **options)
    with pytest.raises(ValueError, match="individual APP"):
        archive_evaluation([{**game, "payable": 31}], **options)
    assert load_catalog(tmp_path) == []
    assert archive_evaluation([game], **options).is_file()
    assert archive_evaluation([game], **options) is None
    [saved] = load_catalog(tmp_path)
    assert saved["frames"] == witness["frames"]
    assert saved["total_app"] == saved["cohort_app"] == 1.22
    assert saved["cohort_totals"] == dict(generated=92, payable=30, locks=100)
    assert archive_evaluation([{**game, "died": True}], **options) is None
    early_death = dict(
        seed=4,
        trajectory=[],
        locks=50,
        died=True,
        counts=dict(attack=13, breaks=0),
        payable=0,
    )
    mixed = tmp_path / "mixed"
    assert archive_evaluation([game, early_death], **{**options, "directory": mixed})
    [saved] = load_catalog(mixed)
    assert saved["cohort_app"] == (122 + 13) / 150
    assert saved["cohort_totals"] == dict(generated=105, payable=30, locks=150)
    assert saved["cohort_survivors"] == 1
    assert list(saved["records"]) == ["offline/zero-garbage/100/individual"]


def test_uniform_pressure_replay_checks_ledger_and_keeps_record_scope(tmp_path):
    import numpy as np

    from qtris.survival.game import MatchedEnv, PressureLaw

    law = PressureLaw(0.15)
    cols = 1 << np.arange(10)
    expected = [
        dict(incoming=3, hole=3, pending_before=0, pending_after=3, pushed=0),
        dict(incoming=0, hole=None, pending_before=3, pending_after=0, pushed=3),
    ]
    games = []
    for pressure in (PressureLaw(), law):
        game = MatchedEnv(13, pressure, 2)
        trace = []
        for keys, ledger in zip(([4, 10], [5, 10]), expected, strict=True):
            before = game.public()["pieces"].tolist()
            played = game.play(tuple(keys))
            after = played.observation
            assert not played.died and not played.lines and not played.attack
            event = dict(
                keys=keys,
                pieces_before=before,
                pieces_after=after["pieces"].tolist(),
                effect=[played.bank, int(after["b2b_combo_garbage"][1]), 0, 0, 0],
                board=((game._board != 0) @ cols).tolist(),
            )
            if pressure.chance:
                event["pressure"] = dict(
                    **ledger, cancelled=0, uncancelled=0, surge=0, broke=False
                )
            trace.append(event)
        games.append(
            dict(
                seed=13,
                locks=2,
                trajectory=trace,
                died=False,
                counts=dict(attack=0, breaks=0),
                payable=0,
            )
        )
    zero, pressured = games
    options = dict(title="Same keys", cap=2, source="test", directory=tmp_path)
    with pytest.raises(ValueError, match="requires its recorded pressure law"):
        archive_evaluation([pressured], **options)
    damaged = deepcopy(pressured)
    damaged["trajectory"][-1]["pressure"]["pushed"] = 2
    with pytest.raises(ValueError, match="pressure ledger differs at lock 2"):
        archive_evaluation([damaged], pressure=law, **options)
    assert load_catalog(tmp_path) == []
    zero_path = archive_evaluation([zero], **options)
    pressure_path = archive_evaluation([pressured], pressure=law, **options)
    assert (
        zero_path.is_file() and pressure_path.is_file() and zero_path != pressure_path
    )
    catalog = load_catalog(tmp_path)
    saved = next(replay for replay in catalog if replay.get("pressure"))
    assert saved["pressure"] == dict(
        law=law.name, chance=0.15, reference_id=law.reference_id
    )
    assert saved["frames"][-1]["pressure"] == pressured["trajectory"][-1]["pressure"]
    assert set(saved["records"]) == {
        f"public/{law.name}/2/individual",
        f"public/{law.name}/2/cohort/13",
    }
    other = next(replay for replay in catalog if "pressure" not in replay)
    assert set(other["records"]) == {
        "public/zero-garbage/2/individual",
        "public/zero-garbage/2/cohort/13",
    }
