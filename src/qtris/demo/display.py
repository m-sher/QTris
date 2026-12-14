"""Shared colors and display coordinates for live games and playback."""

import pygame

BACKGROUND = (15, 20, 30)
PANEL = (24, 32, 46)
CONTROL = (36, 47, 64)
BORDER = (51, 65, 84)
TEXT = (239, 245, 252)
MUTED = (174, 188, 207)
ACCENT = (104, 220, 198)
BLACK = (9, 14, 23)
WARNING = (250, 192, 112)
ERROR = (255, 169, 156)
PIECES = (
    (0, 0, 0),
    (54, 212, 233),
    (86, 122, 246),
    (248, 151, 70),
    (241, 201, 72),
    (99, 204, 120),
    (184, 108, 237),
    (245, 103, 119),
    (125, 140, 159),
)


def draw_cell(screen, rect, kind):
    color = PIECES[kind] if kind else BACKGROUND
    pygame.draw.rect(screen, color, rect, border_radius=3)
    if kind:
        light = tuple((3 * channel + 255) // 4 for channel in color)
        pygame.draw.line(
            screen,
            light,
            (rect.x + 3, rect.y + 2),
            (rect.right - 4, rect.y + 2),
        )


def viewport(size: tuple[int, int], logical_size: tuple[int, int]) -> pygame.Rect:
    width, height = size
    logical_width, logical_height = logical_size
    scale = min(width / logical_width, height / logical_height)
    w, h = max(1, round(logical_width * scale)), max(1, round(logical_height * scale))
    return pygame.Rect((width - w) // 2, (height - h) // 2, w, h)


def logical_point(
    point: tuple[int, int], view: pygame.Rect, logical_size: tuple[int, int]
) -> tuple[float, float]:
    return (
        (point[0] - view.x) * logical_size[0] / view.width,
        (point[1] - view.y) * logical_size[1] / view.height,
    )


def present(window: pygame.Surface, canvas: pygame.Surface, view: pygame.Rect) -> None:
    window.fill(BLACK)
    if view.size != canvas.get_size():
        canvas = pygame.transform.smoothscale(canvas, view.size)
    window.blit(canvas, view)
    pygame.display.flip()
