import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pygame
import pytest

from qtris.cli.demo import main as demo
from qtris.demo.display import logical_point, viewport
from qtris.demo.replay_player import Playback, Recording, play_recording
from qtris.demo.replays import (
    MARKERS,
    SEARCH_HEIGHT,
    SELECTOR,
    AttackRates,
    Gallery,
    RawReplay,
    cohort_rates,
    replay_rates,
)
from qtris.demo.replays import main as show_gallery
from qtris.demo.utils import FrameStore, save_frames_as_video


def entries(count):
    empty = ["0" * 10] * 24
    frames = [
        dict(
            rows=empty,
            pieces=[4, 0, 6, 1, 3, 2, 7],
            bank=-1,
            combo=-1,
            attack=0,
            lines=0,
            last_attack=0,
            keys=[],
        ),
        dict(
            rows=[*empty[:-1], "4400000000"],
            pieces=[6, 0, 1, 3, 2, 7, 5],
            bank=0,
            combo=0,
            attack=2,
            lines=1,
            last_attack=2,
            keys=[4, 10],
        ),
        dict(
            rows=empty,
            pieces=[1, 0, 3, 2, 7, 5, 4],
            bank=4,
            combo=0,
            attack=3,
            lines=2,
            last_attack=1,
            keys=[10],
        ),
    ]
    return [
        dict(
            title=f"Run {i}",
            recorded_at=f"2026-11-30T01:22:{59 - i:02d}-08:00",
            category="public",
            seed=i,
            cohort_app=1.0,
            cohort_games=2,
            locks=2,
            total_app=3.5,
            terminal_payable=4,
            died=False,
            frames=frames,
        )
        for i in range(count)
    ]


@pytest.fixture
def fonts(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    yield
    pygame.quit()


def test_playback_speed_pause_rewind_and_single_frame():
    player = Playback(3, (2, 4, 8, 16), 2)
    assert player.index == 0
    player.toggle()
    player.advance(0.125)
    assert player.index == 1
    player.toggle()
    player.advance(1)
    assert player.index == 1
    player.action("faster")
    player.toggle()
    player.advance(0.0625)
    assert (player.index, player.playing) == (2, False)
    player.toggle()
    assert (player.index, player.playing) == (0, True)
    player.seek(-1)
    assert (player.index, player.playing) == (0, False)
    for length in (0, 1):
        fixed = Playback(length, (30,), 0)
        fixed.toggle()
        fixed.advance(1)
        fixed.seek(12)
        assert (fixed.index, fixed.playing) == (0, False)


def test_warm_replay_separates_current_potential_and_terminal_credit():
    [replay] = entries(1)
    reset, frame, terminal = replay["frames"]
    reset.update(bank=4, attack=10)
    frame.update(bank=5, attack=12)
    terminal.update(bank=5, attack=13)
    replay.update(terminal_payable=5)
    assert replay_rates(replay, 0) == AttackRates()
    assert replay_rates(replay, 1) == AttackRates(generated=2)
    assert replay_rates(replay, 2) == AttackRates(1.5, 0.5, 2)
    assert replay_rates({**replay, "died": True}, 2) == AttackRates(1.5, 0, 1.5)
    assert replay_rates({**replay, "horizon": 3}, 2) == AttackRates(generated=1.5)
    assert replay_rates({**replay, "censored": True}, 2) == AttackRates(generated=1.5)
    assert replay_rates({**replay, "terminal_payable": None}, 2) == AttackRates(
        generated=1.5
    )
    assert replay_rates({**replay, "died": None}, 2) == AttackRates(generated=1.5)
    assert cohort_rates(replay) == AttackRates(total=1)
    totals = dict(generated=3, payable=2, locks=4)
    assert cohort_rates(
        {**replay, "cohort_totals": totals, "cohort_censored": True}
    ) == (AttackRates(generated=0.75))


@pytest.mark.usefixtures("fonts")
def test_rates_render_at_reset_and_update_with_replay_steps(monkeypatch):
    catalog = entries(2)
    catalog[1].update(
        cohort_totals=dict(generated=3, payable=1, locks=4), cohort_survivors=2
    )
    gallery = Gallery(catalog)
    surface = pygame.Surface((1040, 800))
    labels = {}
    original = gallery.right_text

    def right_text(surface, label, right, y, *args):
        labels[right, y] = label
        original(surface, label, right, y, *args)

    monkeypatch.setattr(gallery, "right_text", right_text)

    def column(right):
        return tuple(labels[right, y] for y in (229, 254, 278, 302))

    gallery.draw(surface, (-1, -1))
    assert column(823) == ("0 locks", "–", "–", "–")
    assert column(899) == ("2 locks", "1.500", "2.000", "3.500")
    assert column(978) == ("–", "–", "–", "1.000")

    gallery.select(1)
    gallery.key(pygame.K_RIGHT)
    gallery.draw(surface, (-1, -1))
    assert column(823) == ("1 lock", "2.000", "–", "–")
    assert column(978) == ("4 locks", "0.750", "0.250", "1.000")
    gallery.key(pygame.K_RIGHT)
    gallery.draw(surface, (-1, -1))
    assert column(823) == column(899)


@pytest.mark.usefixtures("fonts")
def test_pressure_scope_appears_in_dropdown_title(monkeypatch):
    catalog = entries(2)
    catalog[0]["pressure"] = {"chance": 0.15}
    gallery = Gallery(catalog)
    gallery.toggle_menu()
    labels = []
    monkeypatch.setattr(
        gallery, "text", lambda _, label, *args, **kwargs: labels.append(label)
    )
    gallery.draw_menu(pygame.Surface((1040, 800)), (-1, -1))
    assert "Run 0  ·  15% pressure" in labels
    assert "Run 1" in labels


@pytest.mark.usefixtures("fonts")
def test_dropdown_scroll_selects_beyond_first_page_and_draws_piece_color(monkeypatch):
    gallery = Gallery(entries(14))
    view = viewport((520, 490), gallery.size)
    point = (view.x + SELECTOR.centerx / 2, view.y + SELECTOR.centery / 2)
    gallery.click(logical_point(point, view, gallery.size))
    assert gallery.menu
    gallery.wheel(-9)
    assert gallery.scroll == 7
    gallery.click((40.5, gallery.menu_rect.top + SEARCH_HEIGHT + 22.5))
    assert not gallery.menu and gallery.selected == 7
    gallery.key(pygame.K_RIGHT)
    surface = pygame.Surface((1040, 800))
    gallery.draw(surface, (-1, -1))
    assert surface.get_at((179, 161 + 23 * 22 + 11))[:3] == (241, 201, 72)
    gallery.key(pygame.K_TAB)
    labels = []
    original = gallery.text

    def text(surface, label, *args, **kwargs):
        labels.append(label)
        original(surface, label, *args, **kwargs)

    monkeypatch.setattr(gallery, "text", text)
    gallery.draw(surface, (-1, -1))
    assert any(
        "1.500 generated  ·  2.000 bank credit  ·  3.500 total APP" in s for s in labels
    )
    gallery.key(pygame.K_END)
    gallery.key(pygame.K_PAGEDOWN)
    gallery.key(pygame.K_RETURN)
    assert gallery.selected == 13 and gallery.player.index == 0


def test_demo_replay_flag_dispatches_without_a_checkpoint(monkeypatch):
    launched = []
    gallery = ModuleType("qtris.demo.replays")
    gallery.main = lambda: launched.append(True)
    monkeypatch.setitem(sys.modules, gallery.__name__, gallery)
    monkeypatch.setattr(sys, "argv", ["demo", "--replays"])
    demo()
    assert launched == [True]


def test_raw_replay_cli_keeps_discarded_frames_and_recorded_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    path = tmp_path / "spectate file.json"
    first = {
        "board": [[0.0] * 10 for _ in range(24)],
        "pieces": [1, 0, 2, 3, 4, 5, 6, 7],
        "b2b_combo_garbage": [-1.0, -1.0, 5.0],
        "game": 1,
        "round": 2,
        "used": False,
        "key_sequence": [0, 4, 10, 11],
        "converted_keys": ["dasLeft", "hardDrop"],
    }
    second = dict(first, used=None, round=3, key_sequence=[10], converted_keys=[])
    data = json.dumps({"mode": "spectate", "frames": [first, second]}).encode()
    path.write_bytes(data)
    events = iter(
        [
            [],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_HOME)],
            [pygame.event.Event(pygame.QUIT)],
        ]
    )
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    labels = {}
    original = RawReplay.text

    def text(view, surface, label, *args, **kwargs):
        labels.setdefault(view.player.index, []).append(label)
        original(view, surface, label, *args, **kwargs)

    monkeypatch.setattr(RawReplay, "text", text)
    demo(["--replays", str(path)])
    assert labels[0].count("Discarded") == 2
    assert "0  ·  4  ·  10  ·  11" in labels[0]
    assert "dasLeft  ·  hardDrop" in labels[0]
    assert "Unconfirmed" in labels[1] and "Empty" in labels[1]
    assert "Frame 2 / 2" in labels[1]
    assert not any("APP" in label for frame in labels.values() for label in frame)
    assert path.read_bytes() == data


def test_raw_replay_errors_and_live_flags_exit_before_display(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "qtris.demo.replays.run_player",
        lambda *args: pytest.fail("Opened a window for invalid arguments"),
    )
    path = tmp_path / "missing.json"
    with pytest.raises(SystemExit, match="Cannot open replay"):
        demo([f"--replays={path}"])
    path.write_text("[]")
    with pytest.raises(SystemExit, match="Cannot open replay"):
        demo(["--replays", str(path)])
    with pytest.raises(SystemExit) as error:
        demo(["--replays", str(path), "--seed", "3"])
    assert error.value.code == 2


def test_restart_reads_latest_catalog_and_renders(monkeypatch):
    loaded = iter([(entries(1), []), (entries(2), [])])
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr("qtris.demo.replays.load_gallery_catalog", lambda: next(loaded))
    quit_event = pygame.event.Event(pygame.QUIT)
    events = iter([[], [quit_event], [], [quit_event]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    seen = []
    original = Gallery.draw

    def draw(gallery, surface, point):
        seen.append(len(gallery.catalog))
        original(gallery, surface, point)

    monkeypatch.setattr(Gallery, "draw", draw)
    show_gallery()
    show_gallery()
    assert seen == [1, 2]


@pytest.mark.usefixtures("fonts")
def test_search_focus_filtering_and_pressure_marks():
    catalog = entries(3)
    catalog[1].update(
        pressure=dict(chance=0.15, law="test uniform"), title="Pressure run"
    )
    catalog[1]["frames"] = [dict(frame) for frame in catalog[1]["frames"]]
    catalog[1]["frames"][1]["pressure"] = dict(incoming=4, pending_after=4)
    catalog[1]["frames"][2]["pressure"] = dict(pushed=3, cancelled=1, pending_after=0)
    gallery = Gallery(catalog)
    view = viewport((1040, 800), gallery.size)

    def event(kind, **values):
        return gallery.handle(pygame.event.Event(kind, **values), view)

    event(pygame.KEYDOWN, key=pygame.K_RIGHT)
    event(pygame.KEYDOWN, key=pygame.K_TAB)
    event(pygame.TEXTINPUT, text="not a match")
    event(pygame.KEYDOWN, key=pygame.K_RETURN)
    assert gallery.menu and gallery.selected == 0 and gallery.player.index == 1
    event(pygame.KEYDOWN, key=pygame.K_DELETE)
    event(pygame.TEXTINPUT, text="2026 pressure 15%")
    assert gallery.matches == [1]
    event(pygame.KEYDOWN, key=pygame.K_RIGHT)
    assert gallery.player.index == 1
    event(pygame.KEYDOWN, key=pygame.K_RETURN)
    assert (gallery.selected, gallery.player.index, gallery.menu) == (1, 0, False)
    assert gallery.markers == [
        (1, 0, MARKERS[0][1]),
        (1, 1, MARKERS[1][1]),
        (2, 0, MARKERS[0][1]),
        (2, 2, MARKERS[2][1]),
        (2, 3, MARKERS[3][1]),
    ]


@pytest.mark.usefixtures("fonts")
def test_resized_scrub_clamps_to_edges_and_releases_on_focus_loss():
    gallery = Gallery(entries(1))
    view = viewport((730, 920), gallery.size)
    track = gallery.timeline

    def event(kind, **values):
        gallery.handle(pygame.event.Event(kind, **values), view)

    def at(x, y):
        return round(view.left + x * view.width / 1040), round(
            view.top + y * view.height / 800
        )

    gallery.player.toggle()
    event(pygame.MOUSEBUTTONDOWN, button=1, pos=(5, 5))
    assert gallery.player.playing
    event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(track.centerx, track.centery))
    assert (gallery.player.index, gallery.player.playing, gallery.dragging) == (
        1,
        False,
        True,
    )
    event(pygame.MOUSEMOTION, pos=(800, 900))
    assert gallery.player.index == 2
    event(pygame.WINDOWFOCUSLOST)
    event(pygame.MOUSEMOTION, pos=(0, 0))
    assert not gallery.dragging and gallery.player.index == 2

    event(pygame.MOUSEBUTTONDOWN, button=1, pos=at(track.right, track.centery))
    event(pygame.MOUSEBUTTONUP, button=1, pos=(0, 0))
    assert not gallery.dragging and gallery.player.index == 0


@pytest.mark.usefixtures("fonts")
def test_frame_store_seeks_and_appends_without_losing_rgb_pixels(monkeypatch):
    screen = pygame.Surface((5, 3))
    frames = FrameStore(screen)
    for i in range(12):
        screen.fill((i, 28, 33))
        screen.set_at((4, 2), (84, 71, i))
        frames.capture(screen)
        assert tuple(frames[0][0, 0]) == (0, 28, 33)
    assert len(frames) == 12
    assert tuple(frames[-1][2, 4]) == (84, 71, 11)
    assert [frame[0, 0, 0] for frame in frames] == list(range(12))
    with pytest.raises(IndexError):
        frames[12]

    def inspect(make_view, caption):
        view = make_view()
        view.draw(pygame.Surface(view.size), (-1, -1))
        assert view.capture.get_at((4, 2))[:3] == (84, 71, 11)
        raise RuntimeError("display closed")

    monkeypatch.setattr("qtris.demo.replay_player.run_player", inspect)
    with pytest.raises(RuntimeError, match="display closed"):
        play_recording(frames, "demo.mp4")
    with pytest.raises(ValueError, match="closed"):
        frames[0]


@pytest.mark.usefixtures("fonts")
def test_rgb_recording_keeps_original_pixels_and_export_sequence(monkeypatch, tmp_path):
    frames = [np.zeros((3, 5, 3), dtype=np.uint8) for _ in range(2)]
    frames[0][1, 3] = 5, 47, 191
    frames[1][2, 4] = 92, 27, 16
    destination = tmp_path / "DemoPlacement1v1.mp4"
    destination.write_bytes(b"existing video")
    saved = []
    output = []

    class Writer:
        def __init__(self, path):
            self.path = path

        def append_data(self, frame):
            saved.append(frame)

        def close(self):
            self.path.write_bytes(b"finished video")
            output.append("closed")

    def writer(path, fps):
        assert path.parent == destination.parent and path.suffix == ".mp4"
        assert path != destination
        output.append((path, fps))
        return Writer(path)

    def verify(path):
        assert output == [(path, 30), "closed"]
        assert path.read_bytes() == b"finished video"
        assert destination.read_bytes() == b"existing video"
        output.append("verified")
        return len(saved), len(saved) / 30

    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace(get_writer=writer))
    monkeypatch.setattr("imageio_ffmpeg.count_frames_and_secs", verify)

    def inspect(make_view, caption):
        recording = make_view()
        surface = pygame.Surface(recording.size)
        recording.draw(surface, (-1, -1))
        np.testing.assert_array_equal(
            pygame.surfarray.array3d(recording.capture).swapaxes(0, 1),
            frames[1],
        )
        recording.key(pygame.K_y)
        assert not recording.prompt
        recording.draw(surface, (-1, -1))
        np.testing.assert_array_equal(
            pygame.surfarray.array3d(recording.capture).swapaxes(0, 1),
            frames[0],
        )
        assert recording.player.end == 1

    monkeypatch.setattr("qtris.demo.replay_player.run_player", inspect)
    play_recording(frames, destination)
    (temporary, fps), *states = output
    assert fps == 30 and states == ["closed", "verified"]
    assert destination.read_bytes() == b"finished video"
    assert not temporary.exists()
    assert list(tmp_path.iterdir()) == [destination]
    assert len(saved) == 12
    assert all(frame is frames[index // 6] for index, frame in enumerate(saved))
    assert tuple(frames[0][1, 3]) == (5, 47, 191)
    assert tuple(frames[1][2, 4]) == (92, 27, 16)


@pytest.mark.parametrize(
    "failure", ["open", "append", "close", "verify", "short", "replace"]
)
def test_video_export_preserves_existing_file_on_failure(
    monkeypatch, tmp_path, failure
):
    destination = tmp_path / "DemoPlacement.mp4"
    destination.write_bytes(b"previous export")
    calls = []

    class Writer:
        def append_data(self, frame):
            calls.append("append")
            if failure == "append":
                raise OSError("append")

        def close(self):
            calls.append("close")
            if failure == "close":
                raise OSError("close")

    def open_writer(path, fps):
        assert path != destination and path.parent == tmp_path and path.suffix == ".mp4"
        calls.append("open")
        path.write_bytes(b"partial export")
        if failure == "open":
            raise OSError("open")
        return Writer()

    def verify(path):
        calls.append("verify")
        if failure == "verify":
            raise RuntimeError("verify")
        return (5 if failure == "short" else 6), 0.2

    def fail_replace(source, target):
        assert failure == "replace"
        assert source.parent == target.parent == tmp_path
        calls.append("replace")
        raise OSError("replace")

    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace(get_writer=open_writer))
    monkeypatch.setattr("imageio_ffmpeg.count_frames_and_secs", verify)
    monkeypatch.setattr(Path, "replace", fail_replace)

    expected_error = {
        "verify": (RuntimeError, "verify"),
        "short": (ValueError, "Expected 6"),
    }.get(failure, (OSError, failure))
    with pytest.raises(expected_error[0], match=expected_error[1]):
        save_frames_as_video([np.zeros((16, 16, 3), dtype=np.uint8)], destination)

    expected_calls = ["open"]
    if failure != "open":
        expected_calls += ["append"] * (1 if failure == "append" else 6) + ["close"]
    if failure in {"verify", "short", "replace"}:
        expected_calls.append("verify")
    if failure == "replace":
        expected_calls.append("replace")
    assert calls == expected_calls
    assert destination.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [destination]


def test_empty_video_export_keeps_existing_file(tmp_path):
    destination = tmp_path / "DemoPlacement.mp4"
    destination.write_bytes(b"previous export")
    with pytest.raises(ValueError, match="No recorded frames"):
        save_frames_as_video([], destination)
    assert destination.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.usefixtures("fonts")
def test_recording_empty_skip_and_failed_save_remain_readable(monkeypatch):
    empty = Recording([], "DemoPlacement.mp4")
    empty.draw(pygame.Surface(empty.size), (-1, -1))
    assert not empty.prompt and empty.player.length == 0

    def fail(*args):
        raise OSError("unwritable output")

    monkeypatch.setattr("qtris.demo.replay_player.save_frames_as_video", fail)
    single = Recording([np.zeros((2, 3, 3), dtype=np.uint8)], "DemoPlacement.mp4")
    single.click(single.save_button.center)
    assert single.prompt and "unwritable output" in single.status
    single.draw(pygame.Surface(single.size), (-1, -1))
    single.click(single.skip_button.center)
    single.key(pygame.K_SPACE)
    assert not single.prompt and not single.player.playing and single.player.end == 0
