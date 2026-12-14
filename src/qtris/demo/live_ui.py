"""Run the resizable live demo and its turn controls."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import monotonic

import numpy as np
import pygame

from qtris.demo.constants import PIECE_DISPLAY
from qtris.demo.display import (
    ACCENT,
    BACKGROUND,
    BLACK,
    BORDER,
    CONTROL,
    ERROR,
    MUTED,
    PANEL,
    TEXT,
    draw_cell,
    logical_point,
    present,
    viewport,
)
from qtris.demo.utils import FrameStore

MAX_EDITABLE_SIMS = 2048


@dataclass(frozen=True)
class LivePlayer:
    name: str
    checkpoint: Path | None
    model: str
    budget: tuple[int, int] | None = None


@dataclass
class LiveGame:
    canvas: pygame.Surface
    players: tuple[LivePlayer, ...]
    advance: Callable[[], str | None]
    frames: FrameStore | None = None
    detail: str = ""
    animating: bool = False


class TurnClock:
    def __init__(self, pps=None):
        self.pps = pps
        self.paused = False
        self.next_turn = 0.0

    def ready(self, now, *, single=False):
        return single or (not self.paused and now >= self.next_turn)

    def start(self, now):
        self.next_turn = now + (1 / self.pps if self.pps else 0)


def duel_result_label(deaths):
    p1_died, p2_died = deaths
    if p1_died and p2_died:
        return "DRAW (both players died)"
    if p1_died:
        return "P2 WINS"
    if p2_died:
        return "P1 WINS"
    return "DRAW (timeout)"


def checkpoint_label(path):
    if path.name == "model" and path.parent.name.startswith("sha256-"):
        digest = path.parent.name.removeprefix("sha256-")
        return f"sha256-{digest[:16]}"
    return str(Path(*path.parts[-2:]))


def count_label(count, singular, plural=None):
    word = singular if count == 1 else plural or f"{singular}s"
    return f"{count:,} {word}"


def resolve_placement_path(path):
    from qtris.training.attack_risk import resolve_checkpoint

    return Path(resolve_checkpoint(Path(path).resolve())).resolve()


def validate_budget(simulations, leaves, *, min_sims):
    if simulations is not None and simulations < min_sims:
        raise ValueError(f"Simulations must be at least {min_sims}")
    if leaves is not None and not 1 <= leaves <= 16:
        raise ValueError("Leaves per round must be between 1 and 16")


@dataclass
class SettingsDraft:
    pace: float | None
    budgets: tuple[tuple[int, int], ...]
    min_sims: int
    initial: tuple[str, ...] = field(init=False)
    values: list[str] = field(init=False)

    def __post_init__(self):
        pace = "" if self.pace is None else str(self.pace)
        values = [pace]
        if self.budgets:
            for column in zip(*self.budgets, strict=True):
                values.append(str(column[0]) if len(set(column)) == 1 else "")
        self.initial = tuple(values)
        self.values = values

    def apply(self, overrides):
        if not self.values[0].strip():
            pps = None
        else:
            try:
                pps = float(self.values[0])
            except ValueError:
                pps = 0
            if not isfinite(pps) or not 0.1 <= pps <= 60:
                raise ValueError("Pace must be between 0.1 and 60 PPS")

        updated = list(overrides)
        for field_index in range(1, len(self.values)):
            if self.values[field_index] == self.initial[field_index]:
                continue
            try:
                value = int(self.values[field_index])
            except ValueError:
                raise ValueError(
                    "Enter a whole number for each search budget"
                ) from None
            if field_index == 1:
                if not self.min_sims <= value <= MAX_EDITABLE_SIMS:
                    raise ValueError(
                        f"Simulations must be {self.min_sims} to {MAX_EDITABLE_SIMS}"
                    )
            else:
                validate_budget(None, value, min_sims=self.min_sims)
            updated[field_index - 1] = value
        return pps, tuple(updated)


class LiveWindow:
    def __init__(self, title, board_size, pps, min_sims, overrides):
        self.title = title
        width, height = board_size
        self.board_rect = pygame.Rect(26, 106, width, height)
        self.sidebar = pygame.Rect(self.board_rect.right + 20, 106, 280, height)
        self.canvas = pygame.Surface((self.sidebar.right + 26, height + 142))
        self.fonts = {
            size: pygame.font.Font(None, size) for size in (20, 22, 24, 34, 42)
        }
        self.turn_clock = TurnClock(pps)
        self.min_sims = min_sims
        self.overrides = overrides
        self.players = ()
        self.game = None
        self.locks = 0
        self.status = ""
        self.failed = False
        self.single = False
        self.draft = None
        self.focus = 0
        self.replace_field = True
        self.error = ""
        right = self.sidebar.right
        self.buttons = {
            "settings": pygame.Rect(right - 104, 35, 104, 38),
            "step": pygame.Rect(right - 190, 35, 76, 38),
            "pause": pygame.Rect(right - 296, 35, 96, 38),
            "restart": pygame.Rect(
                self.sidebar.x + 16, self.sidebar.bottom - 54, 248, 38
            ),
        }
        self.modal = pygame.Rect(0, 0, 470, 390)
        self.modal.center = self.canvas.get_rect().center
        self.inputs = [
            pygame.Rect(self.modal.x + 278, self.modal.y + 86 + i * 52, 160, 38)
            for i in range(3)
        ]
        self.cancel = pygame.Rect(self.modal.x + 27, self.modal.bottom - 59, 100, 38)
        self.apply = pygame.Rect(
            self.modal.right - 206, self.modal.bottom - 59, 178, 38
        )

    def text(self, label, point, size=24, color=TEXT, *, fit=None):
        font = self.fonts[size]
        if fit is not None and font.size(label)[0] > fit:
            tail = label
            while tail and font.size("..." + tail)[0] > fit:
                tail = tail[1:]
            label = "..." + tail
        self.canvas.blit(font.render(label, True, color), point)

    def text_lines(self, label, point, width, size=22, color=MUTED, limit=3):
        words = label.split()
        line = ""
        x, y = point
        for word in words:
            candidate = f"{line} {word}" if line else word
            if line and self.fonts[size].size(candidate)[0] > width:
                self.text(line, (x, y), size, color, fit=width)
                y += size
                limit -= 1
                if not limit:
                    return
                line = word
            else:
                line = candidate
        self.text(line, (x, y), size, color, fit=width)

    def button(self, rect, label, *, active=False, enabled=True):
        color = ACCENT if active else CONTROL
        pygame.draw.rect(self.canvas, color, rect, border_radius=8)
        ink = BLACK if active else TEXT if enabled else MUTED
        text = self.fonts[22].render(label, True, ink)
        self.canvas.blit(text, text.get_rect(center=rect.center))

    def open_settings(self):
        budgets = []
        sims, leaves = self.overrides
        for player in self.players:
            if player.budget is not None:
                base_sims, base_leaves = player.budget
                budgets.append(
                    (
                        base_sims if sims is None else sims,
                        base_leaves if leaves is None else leaves,
                    )
                )
        self.draft = SettingsDraft(self.turn_clock.pps, tuple(budgets), self.min_sims)
        self.focus, self.replace_field, self.error = 0, True, ""
        self.single = False

    def apply_settings(self):
        try:
            pps, overrides = self.draft.apply(self.overrides)
        except ValueError as exc:
            self.error = str(exc)
            return False
        self.draft = None
        self.turn_clock.pps = pps
        self.turn_clock.next_turn = 0.0
        changed = overrides != self.overrides
        self.overrides = overrides
        return changed or bool(self.status)

    def input(self, event, view):
        if event.type == pygame.QUIT:
            return "quit"
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            point = logical_point(event.pos, view, self.canvas.get_size())
            if self.draft:
                if self.cancel.collidepoint(point):
                    self.draft = None
                elif self.apply.collidepoint(point) and self.apply_settings():
                    return "restart"
                elif self.draft:
                    for i, rect in enumerate(self.inputs[: len(self.draft.values)]):
                        if rect.collidepoint(point):
                            self.focus, self.replace_field = i, True
                return None
            if self.buttons["settings"].collidepoint(point):
                self.open_settings()
            elif self.buttons["pause"].collidepoint(point):
                self.toggle_pause()
            elif self.buttons["step"].collidepoint(point):
                self.step()
            elif self.buttons["restart"].collidepoint(point):
                return "restart"
            return None

        if event.type != pygame.KEYDOWN:
            return None
        key = event.key
        if self.draft:
            if key in (pygame.K_ESCAPE, pygame.K_s):
                self.draft = None
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.apply_settings():
                    return "restart"
            elif key == pygame.K_TAB:
                direction = -1 if getattr(event, "mod", 0) & pygame.KMOD_SHIFT else 1
                self.focus = (self.focus + direction) % len(self.draft.values)
                self.replace_field = True
            elif key in (pygame.K_BACKSPACE, pygame.K_DELETE):
                value = self.draft.values[self.focus]
                self.draft.values[self.focus] = (
                    "" if self.replace_field or key == pygame.K_DELETE else value[:-1]
                )
                self.replace_field = False
            else:
                typed = getattr(event, "unicode", "")
                allowed = "0123456789." if self.focus == 0 else "0123456789"
                if typed and typed in allowed:
                    value = "" if self.replace_field else self.draft.values[self.focus]
                    self.draft.values[self.focus] = (value + typed)[:12]
                    self.replace_field = False
        elif key == pygame.K_ESCAPE:
            return "quit"
        elif key == pygame.K_s:
            self.open_settings()
        elif key == pygame.K_SPACE:
            self.toggle_pause()
        elif key == pygame.K_RIGHT:
            self.step()
        elif key == pygame.K_r:
            return "restart"
        return None

    def toggle_pause(self):
        if self.game and not self.status:
            self.turn_clock.paused = not self.turn_clock.paused
            self.turn_clock.next_turn = 0
            self.single = False

    def step(self):
        if self.game and not self.status:
            self.turn_clock.paused = True
            self.single = True

    def draw(self):
        surface = self.canvas
        surface.fill(BACKGROUND)
        self.text("QTris", (26, 27), 42)
        self.text(self.title, (27, 70), 22, MUTED)
        self.button(self.buttons["settings"], "Settings · S")
        self.button(
            self.buttons["step"], "Step", enabled=bool(self.game and not self.status)
        )
        self.button(
            self.buttons["pause"],
            "Resume" if self.turn_clock.paused else "Pause",
            active=bool(self.game and self.turn_clock.paused and not self.status),
            enabled=bool(self.game and not self.status),
        )
        pygame.draw.rect(
            self.canvas, PANEL, self.board_rect.inflate(8, 8), border_radius=8
        )
        if self.game:
            surface.blit(self.game.canvas, self.board_rect)
        pygame.draw.rect(surface, PANEL, self.sidebar, border_radius=12)
        x, y = self.sidebar.x + 16, self.sidebar.y + 16
        status = self.status or (
            "Settings open"
            if self.draft
            else "Paused"
            if self.turn_clock.paused
            else "Playing"
        )
        self.text_lines(status, (x, y), 248, 24, ERROR if self.failed else ACCENT)
        y += 76
        self.text(
            count_label(self.locks, "turn" if len(self.players) == 2 else "lock"),
            (x, y),
            34,
        )
        pace = (
            f"{self.turn_clock.pps:g} PPS cap"
            if self.turn_clock.pps
            else "Display pace · up to 60 PPS"
        )
        self.text(pace, (x, y + 38), 22, MUTED)
        y += 81
        for player in self.players:
            card = pygame.Rect(x - 2, y, 252, 108)
            pygame.draw.rect(surface, CONTROL, card, border_radius=8)
            self.text(player.name, (x + 9, y + 9), 24)
            self.text(player.model, (x + 9, y + 35), 20, MUTED, fit=234)
            if player.checkpoint is not None:
                self.text(
                    checkpoint_label(player.checkpoint),
                    (x + 9, y + 56),
                    20,
                    MUTED,
                    fit=234,
                )
            if player.budget is not None:
                sims, leaves = player.budget
                label = (
                    f"{count_label(sims, 'simulation')} · "
                    f"{count_label(leaves, 'leaf', 'leaves')}"
                    if sims
                    else "0 simulations"
                )
            elif player.checkpoint is None:
                label = "Public beam search"
            else:
                label = "Single-pass inference"
            self.text(label, (x + 9, y + 79), 20, ACCENT)
            y += 118
        if self.game and self.game.detail:
            self.text_lines(self.game.detail, (x, y + 6), 248)
        self.button(
            self.buttons["restart"], "Retry · R" if self.failed else "Restart · R"
        )
        self.text(
            "Space  pause   ·   Right  step   ·   R  restart",
            (26, surface.get_height() - 27),
            20,
            MUTED,
        )
        if self.draft:
            self.draw_settings()

    def draw_settings(self):
        shade = pygame.Surface(self.canvas.get_size(), pygame.SRCALPHA)
        shade.fill((4, 9, 16, 195))
        self.canvas.blit(shade, (0, 0))
        pygame.draw.rect(self.canvas, PANEL, self.modal, border_radius=14)
        pygame.draw.rect(self.canvas, BORDER, self.modal, width=1, border_radius=14)
        x, y = self.modal.x + 27, self.modal.y + 22
        self.text("Live settings", (x, y), 34)
        for i, (value, label) in enumerate(
            zip(
                self.draft.values,
                ("Pace cap (PPS)", "MCTS simulations", "Leaves per round"),
            )
        ):
            rect = self.inputs[i]
            self.text(label, (x, rect.y + 10), 24)
            pygame.draw.rect(self.canvas, BLACK, rect, border_radius=6)
            color = ACCENT if self.focus == i else BORDER
            pygame.draw.rect(self.canvas, color, rect, width=1, border_radius=6)
            placeholder = "Display pace" if i == 0 else "Per player"
            self.text(
                value or placeholder,
                (rect.x + 12, rect.y + 10),
                22,
                TEXT if value else MUTED,
            )
        detail = self.error or (
            "Search changes start a fresh game with the same seed."
            if self.draft.budgets
            else "Blank uses display pace, up to 60 PPS."
        )
        self.text_lines(
            detail, (x, self.modal.y + 246), 407, 22, ERROR if self.error else MUTED
        )
        self.button(self.cancel, "Cancel")
        changed = self.draft.values[1:] != list(self.draft.initial[1:])
        label = "Apply & restart" if changed or self.status else "Apply"
        self.button(self.apply, label, active=True)


def run_live(
    title, board_size, open_game, *, pps=None, min_sims=0, overrides=(None, None)
):
    """Play one or more fresh games and return the final recorded frames."""
    pygame.display.init()
    pygame.font.init()
    try:
        ui = LiveWindow(title, board_size, pps, min_sims, overrides)
        desktop_w, desktop_h = pygame.display.get_desktop_sizes()[0]
        width, height = ui.canvas.get_size()
        initial = viewport(
            (min(width, desktop_w), min(height, int(desktop_h * 0.9))), (width, height)
        )
        window = pygame.display.set_mode(initial.size, pygame.RESIZABLE)
        pygame.display.set_caption(f"QTris · {title}")
        clock = pygame.time.Clock()

        def paint():
            ui.draw()
            view = viewport(window.get_size(), ui.canvas.get_size())
            present(window, ui.canvas, view)

        while True:
            ui.game = None
            ui.status, ui.failed, ui.single, ui.locks = (
                "Loading player...",
                False,
                False,
                0,
            )
            ui.turn_clock.next_turn = 0.0
            paint()
            try:
                with open_game(ui.overrides) as game:
                    ui.game, ui.players, ui.status = game, game.players, ""
                    result = _turn_loop(ui, window, paint, clock)
            except Exception as exc:
                ui.status, ui.failed = str(exc) or type(exc).__name__, True
                print(f"QTris: {ui.status}", flush=True)
                result = _turn_loop(ui, window, paint, clock)
            if result == "recording":
                return ui.game.frames
            if ui.game and ui.game.frames is not None:
                ui.game.frames.close()
            if result != "restart":
                return None
            game = None
    finally:
        pygame.display.quit()
        pygame.font.quit()


def _turn_loop(ui, window, paint, clock):
    paint()
    while True:
        events = pygame.event.get()
        view = viewport(window.get_size(), ui.canvas.get_size())
        for event in events:
            action = ui.input(event, view)
            if action:
                return action
        now = monotonic()
        if (
            ui.game
            and not ui.status
            and not ui.draft
            and ui.turn_clock.ready(now, single=ui.single)
        ):
            ui.turn_clock.start(now)
            ui.single = False
            result = ui.game.advance()
            if not ui.game.animating:
                ui.locks += 1
            if result:
                ui.status = result
                if ui.game.frames is not None:
                    paint()
                    return "recording"
            paint()
        elif events:
            paint()
        clock.tick(60)


def draw_public_board(surface, font, x, board, observation, attack):
    def label(text, pos, color=TEXT):
        surface.blit(font.render(text, True, color), pos)

    pygame.draw.rect(surface, PANEL, (x + 4, 4, 368, 596), border_radius=10)
    field = pygame.Rect(x + 14, 15, 210, 504)
    pygame.draw.rect(surface, BLACK, field)
    for row, cells in enumerate(board):
        for col, kind in enumerate(cells):
            rect = pygame.Rect(field.x + col * 21 + 1, field.y + row * 21 + 1, 19, 19)
            draw_cell(surface, rect, kind)
    pygame.draw.rect(surface, BORDER, field, width=1)
    pygame.draw.line(
        surface, BORDER, (field.x, field.y + 84), (field.right - 1, field.y + 84)
    )
    for i, (kind, title) in enumerate(
        zip(
            observation["pieces"],
            ("Active", "Hold", "Next 1", "Next 2", "Next 3", "Next 4", "Next 5"),
            strict=True,
        )
    ):
        y = 15 + i * 72
        card = pygame.Rect(x + 235, y, 126, 66)
        pygame.draw.rect(surface, BLACK, card, border_radius=8)
        label(title, (card.x + 9, card.y + 7), MUTED)
        if kind:
            for row, col in np.argwhere(PIECE_DISPLAY[kind]):
                rect = pygame.Rect(card.x + 48 + col * 9, card.y + 23 + row * 9, 8, 8)
                draw_cell(surface, rect, kind)
    bank, combo, pending = observation["b2b_combo_garbage"].astype(int)
    label(
        f"Attack {attack:,}    B2B {bank if bank >= 0 else 'off'}",
        (x + 15, 538),
        ACCENT,
    )
    label(f"Combo {max(0, combo + 1)}    Pending {pending}", (x + 15, 568), MUTED)
