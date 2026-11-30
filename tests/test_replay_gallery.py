import sys
from types import ModuleType

import pygame
import pytest

from qtris.cli.demo import main as demo
from qtris.demo.replays import (
    COLORS,
    SELECTOR,
    AttackRates,
    Gallery,
    Playback,
    logical_point,
    viewport,
)
from qtris.demo.replays import main as show_gallery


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
            frames=frames,
        )
        for i in range(count)
    ]


@pytest.fixture
def fonts():
    pygame.font.init()
    yield
    pygame.font.quit()


def test_playback_speed_pause_rewind_and_archive_choice():
    player = Playback(entries(2))
    assert player.index == 0 and player.rates_at(player.index) == AttackRates()
    player.toggle()
    player.advance(0.125)
    assert (player.index, player.rates_at(player.index)) == (
        1,
        AttackRates(2.0, 0, 2.0),
    )
    player.toggle()
    player.advance(1)
    assert player.index == 1
    player.set_rate(1)
    player.toggle()
    player.advance(0.0625)
    assert (player.index, player.rates_at(player.index), player.playing) == (
        2,
        AttackRates(1.5, 2.0, 3.5),
        False,
    )
    player.seek(-1)
    assert player.index == 0
    player.toggle()
    player.select(1)
    assert (player.replay["title"], player.index, player.playing) == ("Run 1", 0, False)


def test_warm_replay_rate_counts_new_generated_attack_and_payable_bank():
    catalog = entries(1)
    reset, frame, terminal = catalog[0]["frames"]
    reset.update(bank=4, attack=10)
    frame.update(bank=5, attack=12)
    terminal.update(bank=5, attack=13)
    player = Playback(catalog)
    assert player.rates_at(0) == AttackRates()
    assert player.rates_at(1) == AttackRates(2, 1, 3)
    assert player.rates_at(player.end) == AttackRates(1.5, 0.5, 2)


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
    assert column(823) == ("1 lock", "2.000", "0.000", "2.000")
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
    view = viewport((520, 490))
    point = (view.x + SELECTOR.centerx / 2, view.y + SELECTOR.centery / 2)
    gallery.click(logical_point(point, view))
    assert gallery.menu
    gallery.wheel(-9)
    assert gallery.scroll == 7
    gallery.click((40.5, gallery.menu_rect.top + 22.5))
    assert not gallery.menu and gallery.player.selected == 7
    gallery.key(pygame.K_RIGHT)
    surface = pygame.Surface((1040, 800))
    gallery.draw(surface, (-1, -1))
    assert surface.get_at((179, 161 + 23 * 22 + 11))[:3] == COLORS[4]
    gallery.key(pygame.K_TAB)
    labels = []
    original = gallery.text

    def text(surface, label, *args, **kwargs):
        labels.append(label)
        original(surface, label, *args, **kwargs)

    monkeypatch.setattr(gallery, "text", text)
    gallery.draw(surface, (-1, -1))
    assert any(
        "1.500 generated + 2.000 banked  ·  3.500 total APP" in s for s in labels
    )
    gallery.key(pygame.K_END)
    gallery.key(pygame.K_PAGEDOWN)
    gallery.key(pygame.K_RETURN)
    assert gallery.player.selected == 13 and gallery.player.index == 0


def test_demo_replay_flag_dispatches_without_a_checkpoint(monkeypatch):
    launched = []
    gallery = ModuleType("qtris.demo.replays")
    gallery.main = lambda: launched.append(True)
    monkeypatch.setitem(sys.modules, gallery.__name__, gallery)
    monkeypatch.setattr(sys, "argv", ["demo", "--replays"])
    demo()
    assert launched == [True]


def test_restart_reads_latest_catalog_and_renders(monkeypatch):
    archive = ModuleType("qtris.demo.replay_archive")
    loaded = iter([entries(1), entries(2)])
    archive.load_catalog = lambda: next(loaded)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setitem(sys.modules, archive.__name__, archive)
    quit_event = pygame.event.Event(pygame.QUIT)
    events = iter([[], [quit_event], [], [quit_event]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    seen = []
    original = Gallery.draw

    def draw(gallery, surface, point):
        seen.append(len(gallery.player.catalog))
        original(gallery, surface, point)

    monkeypatch.setattr(Gallery, "draw", draw)
    show_gallery()
    show_gallery()
    assert seen == [1, 2]
