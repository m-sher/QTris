from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pygame
import pytest

from qtris.demo.display import viewport
from qtris.demo.live_ui import (
    LiveGame,
    LivePlayer,
    LiveWindow,
    SettingsDraft,
    TurnClock,
    checkpoint_label,
    count_label,
    run_live,
)
from qtris.demo.panels import draw_bcg_panel, draw_board_area, generated_app
from qtris.demo.utils import FrameStore


def key(code, text=""):
    return pygame.event.Event(pygame.KEYDOWN, key=code, unicode=text)


def test_turn_clock_caps_start_times_and_does_not_bank_turns():
    pace = TurnClock(4)
    assert pace.ready(10)
    pace.start(10)
    assert not pace.ready(10.24)
    assert pace.ready(10.25)
    pace.start(15)
    assert not pace.ready(15.24)
    pace.paused = True
    assert not pace.ready(20)
    assert pace.ready(20, single=True)


def test_settings_preserve_distinct_profiles_until_a_field_is_edited():
    draft = SettingsDraft(12, ((256, 8), (80, 16)), 1)
    assert draft.values == ["12", "", ""]
    draft.values[0] = "2.5"
    assert draft.apply((None, None)) == (2.5, (None, None))
    draft.values[2] = "16"
    assert draft.apply((None, None)) == (2.5, (None, 16))
    draft.values[2] = "17"
    with pytest.raises(ValueError, match="between 1 and 16"):
        draft.apply((None, None))
    draft.values[2] = ""
    draft.values[1] = "0"
    with pytest.raises(ValueError, match="1 to 2048"):
        draft.apply((None, None))
    assert SettingsDraft(None, (), 0).values == [""]


def test_live_loop_steps_while_paused_and_closes_before_restarting(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    quit_event = pygame.event.Event(pygame.QUIT)
    batches = iter(
        [
            [key(pygame.K_SPACE)],
            [key(pygame.K_RIGHT)],
            [],
            [
                key(pygame.K_s),
                key(pygame.K_TAB),
                key(pygame.K_3, "3"),
                key(pygame.K_RETURN),
            ],
            [key(pygame.K_RIGHT)],
            [quit_event],
        ]
    )
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches, [quit_event]))
    calls = []
    recordings = []

    @contextmanager
    def open_game(overrides):
        calls.append(("open", overrides))
        simul = 256 if overrides[0] is None else overrides[0]
        screen = pygame.Surface((376, 604))
        frames = FrameStore(screen)
        recordings.append(frames)

        def advance():
            calls.append(("step", simul))
            frames.capture(screen)

        try:
            yield LiveGame(
                screen,
                (LivePlayer("Player", Path("test-checkpoint"), "MCTS", (simul, 8)),),
                advance,
                frames,
            )
        finally:
            calls.append(("close", simul))

    assert run_live("Settings", (376, 604), open_game) is None
    for frames in recordings:
        with pytest.raises(ValueError, match="closed"):
            frames[0]
    assert calls == [
        ("open", (None, None)),
        ("step", 256),
        ("close", 256),
        ("open", (3, None)),
        ("step", 3),
        ("close", 3),
    ]


def test_settings_button_tracks_the_letterboxed_canvas():
    pygame.font.init()
    try:
        ui = LiveWindow("Solo", (376, 604), None, 0, (None, None))
        width, height = ui.canvas.get_size()
        view = viewport((380, 500), (width, height))
        x, y = ui.buttons["settings"].center
        point = (
            view.x + round(x * view.width / width),
            view.y + round(y * view.height / height),
        )
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point)
        assert ui.input(click, view) is None
        assert ui.draft is not None
        assert ui.draft.values == [""]
    finally:
        pygame.font.quit()


def test_checkpoint_and_count_labels():
    digest = "51b3f915856b109968e0ffc" * 3
    assert (
        checkpoint_label(Path(f"objects/sha256-{digest}/model"))
        == "sha256-51b3f915856b1099"
    )
    assert checkpoint_label(Path("checkpoints/1v1_placement_az/ckpt-1325")) == (
        "1v1_placement_az/ckpt-1325"
    )
    assert count_label(1, "lock") == "1 lock"
    assert count_label(1, "leaf", "leaves") == "1 leaf"
    assert count_label(8, "leaf", "leaves") == "8 leaves"


def test_diagnostic_heatmaps_keep_their_rgb_pixels():
    pygame.font.init()
    try:
        surface = pygame.Surface((870, 800))
        font = pygame.font.Font(None, 20)
        scores = np.arange(12 * 5 * 3, dtype=np.uint8).reshape(12, 5, 3)
        maps = np.stack((scores, scores[::-1], scores[:, ::-1]))
        draw_board_area(
            surface,
            font,
            np.zeros((24, 10), dtype=np.uint8),
            [0] * 7,
            scores,
            np.zeros((24, 4, 3), dtype=np.uint8),
        )
        draw_bcg_panel(surface, font, maps, [-1, -1, 0])
        rgb = pygame.surfarray.array3d(surface).swapaxes(0, 1)
        np.testing.assert_array_equal(
            rgb[:600, 415:665], scores.repeat(50, axis=0).repeat(50, axis=1)
        )
        for i, heatmap in enumerate(maps):
            y = 28 + i * 198
            np.testing.assert_array_equal(
                rgb[y : y + 168, 720:810],
                heatmap.repeat(14, axis=0).repeat(18, axis=1),
            )
    finally:
        pygame.font.quit()


def test_generated_app_uses_completed_locks():
    assert generated_app(0, 0) == "n/a"
    assert generated_app(3, 2) == "1.50"
