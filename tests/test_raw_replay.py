import json

import pytest

from qtris.demo.raw_replay import load_raw_replay


def _frame(**overrides):
    return {
        "board": [[0.0] * 10 for _ in range(23)] + [[1.0, 0.0] * 5],
        "pieces": [1, 0, 7, 3, 4, 5, 6, 2, 1],
        "b2b_combo_garbage": [4.0, -1.0, 3.0],
        **overrides,
    }


def test_reads_tagged_frames_in_file_order_without_modifying_input(tmp_path):
    path = tmp_path / "spectate.json"
    frames = [
        _frame(
            game=1,
            round=2,
            used=False,
            key_sequence=[0, 1, 10, 11, 11],
            converted_keys=["hold", "hardDrop"],
        ),
        _frame(game=1, round=1, used=None, key_sequence=[], converted_keys=[]),
        _frame(game=None, round=None, key_sequence=None, converted_keys=None),
    ]
    original = json.dumps({"mode": "spectate", "frames": frames}, indent=2).encode()
    path.write_bytes(original)

    mode, result = load_raw_replay(path)

    assert mode == "spectate"
    assert [frame["round"] for frame in result] == [2, 1, None]
    assert result[0] == {
        "rows": ["0000000000"] * 23 + ["8080808080"],
        "pieces": [1, 0, 7, 3, 4, 5, 6],
        "bank": 4,
        "combo": -1,
        "pending": 3,
        "game": 1,
        "round": 2,
        "used": False,
        "key_sequence": [0, 1, 10, 11, 11],
        "converted_keys": ["hold", "hardDrop"],
    }
    assert result[1]["used"] is None
    assert result[1]["key_sequence"] == result[1]["converted_keys"] == []
    assert "used" not in result[2]
    assert result[2]["key_sequence"] is result[2]["converted_keys"] is None
    assert path.read_bytes() == original


@pytest.mark.parametrize("metadata", [{}, {"mode": None}, {"mode": "play"}])
def test_reads_untagged_frames_with_missing_actions(tmp_path, metadata):
    path = tmp_path / "untagged.json"
    path.write_text(json.dumps({**metadata, "frames": [_frame()]}), encoding="utf-8")

    mode, (frame,) = load_raw_replay(path)

    assert mode == metadata.get("mode")
    assert frame["game"] is frame["round"] is None
    assert frame["key_sequence"] is frame["converted_keys"] is None
    assert "used" not in frame


@pytest.mark.parametrize(
    "override,field",
    [
        ({"board": [[0] * 10] * 25}, "board"),
        ({"board": [[0] * 9] * 24}, "board"),
        ({"board": [[False] * 10] * 24}, "board"),
        ({"pieces": [1] * 6}, "pieces"),
        ({"pieces": [1] * 6 + [8]}, "pieces"),
        ({"b2b_combo_garbage": [4, 0]}, "b2b_combo_garbage"),
        ({"b2b_combo_garbage": [4, 0.5, 3]}, "combo"),
        ({"b2b_combo_garbage": [4, 0, -1]}, "pending"),
        ({"game": True}, "game"),
        ({"round": 2.0}, "round"),
        ({"used": 0}, "used"),
        ({"key_sequence": [10, 12]}, "key_sequence"),
        ({"key_sequence": [10, False]}, "key_sequence"),
        ({"converted_keys": ["hardDrop\n"]}, "converted_keys"),
        ({"converted_keys": ["x" * 65]}, "converted_keys"),
        ({"converted_keys": ["hardDrop"] * 65}, "converted_keys"),
    ],
)
def test_malformed_frames_report_index(tmp_path, override, field):
    path = tmp_path / "bad-frame.json"
    path.write_text(
        json.dumps({"frames": [_frame(), _frame(**override)]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=rf"Frame 1: .*{field}"):
        load_raw_replay(path)


@pytest.mark.parametrize(
    "content,reason",
    [
        (b"", "Invalid replay JSON"),
        (b"\xff", "Invalid replay JSON"),
        (b"{", "Invalid replay JSON"),
        (b"[]", "Replay must be an object"),
        (b'{"frames":[]}', "nonempty frames"),
        (b'{"frames":[null]}', "Frame 0"),
        (b'{"frames":[NaN]}', "nonfinite JSON"),
        (b'{"mode": "play\\u202e", "frames": [{}]}', "Replay mode"),
    ],
)
def test_malformed_or_empty_files(tmp_path, content, reason):
    path = tmp_path / "bad-replay.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=reason):
        load_raw_replay(path)


def test_io_errors_propagate(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_replay(tmp_path / "missing.json")
