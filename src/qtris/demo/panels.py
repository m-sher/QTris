"""Draw fixed-size diagnostic game frames and track their running maxima."""

import numpy as np
import pygame

from qtris.demo.constants import PIECE_DISPLAY
from qtris.demo.display import (
    ACCENT,
    BLACK,
    BORDER,
    MUTED,
    PANEL,
    PIECES,
    TEXT,
    draw_cell,
)

BOARD_ORIGIN_X = 27
BOARD_ORIGIN_Y = 2
BOARD_CELL = 25
DEATH_HEIGHT_WARN = 18

BCG_PANEL_X = 720
BCG_LABELS = ("B2B bank", "Combo", "Pending garbage")
_STAT_LABELS = (("b2b", "B2B"), ("combo", "Combo"), ("spike", "Spike"))


class MaxStatTracker:
    """Tracks episode and run maxima for b2b, combo, and spike.

    A spike is the total attack over consecutive attacking placements; it
    resets whenever a placement deals no attack.
    """

    def __init__(self):
        self.episode = {key: 0 for key, _ in _STAT_LABELS}
        self.run = {key: 0 for key, _ in _STAT_LABELS}
        self._spike = 0

    def reset_episode(self):
        self.episode = {key: 0 for key, _ in _STAT_LABELS}
        self._spike = 0

    def update(self, b2b, combo, attack):
        """Fold in one step's values; returns (episode, run) max snapshots."""
        self._spike = self._spike + int(attack) if attack > 0 else 0
        for key, val in (
            ("b2b", int(b2b)),
            ("combo", int(combo)),
            ("spike", self._spike),
        ):
            self.episode[key] = max(self.episode[key], val)
            self.run[key] = max(self.run[key], val)
        return dict(self.episode), dict(self.run)


def generated_app(attack, locks):
    return f"{attack / locks:.2f}" if locks else "n/a"


def draw_text(screen, font, text, x, y, color=TEXT):
    screen.blit(font.render(text, True, color), (x, y))


def draw_metric_card(screen, font, small_font, rect, heading, lines, color=ACCENT):
    pygame.draw.rect(screen, PANEL, rect, border_radius=8)
    x, y = rect.x + 12, rect.y + 9
    draw_text(screen, small_font, heading, x, y, color)
    pygame.draw.line(screen, BORDER, (x, y + 19), (rect.right - 12, y + 19))
    for i, line in enumerate(lines):
        draw_text(screen, font, line, x, y + 27 + i * 18)


def draw_info_panel(screen, font, small_font, reward, state, maxima, action):
    """Draw solo diagnostics below the playfield and heatmaps."""
    episode, run = maxima
    max_lines = [
        f"{label:<5}  {episode[key]} / {run[key]}" for key, label in _STAT_LABELS
    ]
    for left, width, heading, lines in (
        (8, 282, "Lock reward / pre-lock value", reward),
        (300, 274, "Episode totals", state),
        (584, 278, "Maxima: episode / run", max_lines),
    ):
        draw_metric_card(
            screen,
            font,
            small_font,
            pygame.Rect(left, 628, width, 118),
            heading,
            lines,
        )
    action_box = pygame.Rect(8, 755, 854, 37)
    pygame.draw.rect(screen, PANEL, action_box, border_radius=8)
    draw_text(screen, small_font, "LAST ACTION", 20, 767, ACCENT)
    draw_text(screen, font, action or "n/a", 128, 765)


def draw_playfield(screen, board, x, y):
    """Draw the bottom 24 rows on a 25-pixel cell grid."""
    field = pygame.Rect(x, y, 250, 600)
    pygame.draw.rect(screen, BLACK, field)
    pygame.draw.rect(screen, BORDER, field.inflate(2, 2), width=1)
    for row, cells in enumerate(board):
        for col, kind in enumerate(cells):
            rect = pygame.Rect(x + col * 25 + 1, y + row * 25 + 1, 23, 23)
            draw_cell(screen, rect, kind)
    pygame.draw.line(screen, BORDER, (x, y + 100), (field.right - 1, y + 100))


def draw_piece_queue(screen, font, pieces, x, y):
    """Draw active, hold, and preview cards in observation order."""
    for i, kind in enumerate(pieces):
        card = pygame.Rect(x, y + i * 86, 122, 80)
        pygame.draw.rect(screen, PANEL, card, border_radius=8)
        label = ("ACTIVE", "HOLD")[i] if i < 2 else f"NEXT {i - 1}"
        draw_text(screen, font, label, card.x + 10, card.y + 8, MUTED)
        if not kind:
            draw_text(screen, font, "Empty", card.x + 10, card.y + 39, MUTED)
            continue
        coords = np.argwhere(PIECE_DISPLAY[kind])
        coords -= coords.min(axis=0)
        height, width = (coords.max(axis=0) + 1) * 15
        left = card.centerx - width // 2
        top = card.y + 48 - height // 2
        for row, col in coords:
            tile = pygame.Rect(left + col * 15, top + row * 15, 14, 14)
            draw_cell(screen, tile, kind)


def _blit_rgb(screen, rgb, rect):
    surface = pygame.surfarray.make_surface(rgb.transpose(1, 0, 2))
    screen.blit(pygame.transform.scale(surface, rect.size), rect)


def draw_garbage_meter(screen, garbage, x, y):
    pygame.draw.rect(screen, PANEL, (x + 2, y, 19, 600), border_radius=5)
    for row in np.flatnonzero(garbage[:, 0, 0]):
        pygame.draw.rect(
            screen,
            PIECES[7],
            (x + 5, y + int(row) * 25 + 2, 13, 21),
            border_radius=3,
        )


def draw_board_area(screen, font, board, pieces, scores, garbage):
    """Draw the solo board, queue and attention map."""
    draw_playfield(screen, board, BOARD_ORIGIN_X, BOARD_ORIGIN_Y)
    draw_piece_queue(screen, font, pieces, 285, BOARD_ORIGIN_Y)
    draw_garbage_meter(screen, garbage, 0, BOARD_ORIGIN_Y)
    pygame.draw.rect(screen, BORDER, (414, 0, 252, 601), width=1)
    _blit_rgb(screen, scores, pygame.Rect(415, 0, 250, 600))
    draw_text(screen, font, "PRE-LOCK PIECE ATTENTION", 415, 607, MUTED)
    draw_text(screen, font, "BOARD / GARBAGE METER", 27, 607, MUTED)
    draw_text(screen, font, "PRE-LOCK STATS", BCG_PANEL_X, 607, MUTED)


def draw_death_envelope(
    screen, env, origin_x=BOARD_ORIGIN_X, origin_y=BOARD_ORIGIN_Y, cell=BOARD_CELL
):
    """Highlight the spawn envelope once a column exceeds the warning height."""
    from TetrisEnv.PyTetrisEnv import SPAWN_ENVELOPE

    if int(env._get_heights(env._board).max()) <= DEATH_HEIGHT_WARN:
        return
    offset = env._board.shape[0] - 24  # buffer rows above the rendered 24-row slice
    overlay = pygame.Surface((cell, cell), pygame.SRCALPHA)
    overlay.fill((255, 0, 0, 110))
    for board_row, col in SPAWN_ENVELOPE:
        slice_row = int(board_row) - offset
        if 0 <= slice_row < 24:
            screen.blit(
                overlay,
                (origin_x + int(col) * cell, origin_y + slice_row * cell),
            )


def draw_bcg_panel(screen, font, heatmaps, values):
    """Draw the B2B, combo, and pending-garbage attention maps."""
    for i, (label, heatmap, value) in enumerate(
        zip(BCG_LABELS, heatmaps, values, strict=True)
    ):
        y = 8 + i * 198
        draw_text(screen, font, f"{label}: {value}", BCG_PANEL_X, y, TEXT)
        _blit_rgb(screen, heatmap, pygame.Rect(BCG_PANEL_X, y + 20, 90, 168))


def draw_step_counter(screen, font, step, num_steps):
    """Draw the completed lock count below the piece queue."""
    label = f"Lock {step}/{num_steps}" if step else f"Lock limit {num_steps}"
    draw_text(screen, font, label, 285, 607, ACCENT)
