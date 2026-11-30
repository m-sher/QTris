"""Play archived QTris locks in a checkpoint-free pygame gallery."""

from dataclasses import dataclass
from datetime import datetime

import pygame

from qtris.demo.constants import PIECE_COLORS, PIECE_DISPLAY


WIDTH, HEIGHT = 1040, 800
BACKGROUND = (15, 20, 30)
PANEL = (24, 32, 46)
CONTROL = (36, 47, 64)
BORDER = (51, 65, 84)
TEXT = (239, 245, 252)
MUTED = (174, 188, 207)
ACCENT = (104, 220, 198)
BLACK = (9, 14, 23)
COLORS = tuple(tuple(color) for color in PIECE_COLORS.tolist())
NAMES = " IJLOSTZ"
SOURCE = {
    "public": ("Public policy", ACCENT),
    "attention": ("Attention policy", (187, 161, 250)),
    "offline": ("Offline oracle", (250, 192, 112)),
}
KEYS = {
    0: "Start",
    1: "Hold",
    2: "Left",
    3: "Right",
    4: "DAS left",
    5: "DAS right",
    6: "CW",
    7: "CCW",
    8: "180°",
    9: "Soft drop",
    10: "Hard drop",
}
RATES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SELECTOR = pygame.Rect(28, 73, 984, 57)
MENU_ROWS, MENU_HEIGHT = 7, 45
TIMELINE = pygame.Rect(28, 718, 799, 10)
BUTTONS = {
    "restart": pygame.Rect(28, 746, 109, 36),
    "previous": pygame.Rect(145, 746, 118, 36),
    "play": pygame.Rect(271, 746, 126, 36),
    "next": pygame.Rect(405, 746, 118, 36),
    "slower": pygame.Rect(839, 746, 40, 36),
    "faster": pygame.Rect(972, 746, 40, 36),
}


def recorded_at(value):
    return datetime.fromisoformat(value).astimezone().strftime("%b %d, %Y  %H:%M:%S %Z")


def payable(frame):
    bank = frame["bank"]
    return frame.get("payable", bank if bank >= 4 else 0)


def app_text(value):
    return f"{value:.3f}" if value is not None else "–"


def replay_title(replay):
    title = replay["title"]
    if pressure := replay.get("pressure"):
        return f"{title}  ·  {pressure['chance'] * 100:g}% pressure"
    return title


@dataclass(frozen=True)
class AttackRates:
    generated: float | None = None
    payable_b2b: float | None = None
    total: float | None = None


def attack_rates(generated, payable_b2b, locks):
    if not locks:
        return AttackRates()
    return AttackRates(
        generated / locks, payable_b2b / locks, (generated + payable_b2b) / locks
    )


def replay_rates(replay, index):
    frames = replay["frames"]
    first, frame = frames[0], frames[index]
    return attack_rates(
        frame["attack"] - first["attack"], payable(frame) - payable(first), index
    )


def last_clears(frames):
    last = None
    result = []
    for index, frame in enumerate(frames):
        if frame["lines"]:
            last = index
        result.append(last)
    return result


@dataclass
class Playback:
    catalog: list
    selected: int = 0
    index: int = 0
    playing: bool = False
    rate: int = 2
    remainder: float = 0.0

    @property
    def replay(self):
        return self.catalog[self.selected]

    @property
    def frame(self):
        return self.replay["frames"][self.index]

    @property
    def end(self):
        return len(self.replay["frames"]) - 1

    def select(self, index):
        self.selected = index
        self.seek(0)

    def seek(self, index):
        self.index = max(0, min(index, self.end))
        self.remainder = 0.0
        self.playing = False

    def toggle(self):
        if not self.end:
            return
        if self.index == self.end:
            self.seek(0)
        self.playing = not self.playing

    def set_rate(self, delta):
        self.rate = max(0, min(self.rate + delta, len(RATES) - 1))

    def advance(self, seconds):
        if not self.playing:
            return
        self.remainder += seconds * 8 * RATES[self.rate]
        count = int(self.remainder)
        self.remainder -= count
        self.index = min(self.index + count, self.end)
        if self.index == self.end:
            self.playing = False

    def rates_at(self, index):
        return replay_rates(self.replay, index)


class Gallery:
    def __init__(self, catalog):
        self.player = Playback(catalog)
        self.clears = [last_clears(replay["frames"]) for replay in catalog]
        self.stamps = [recorded_at(replay["recorded_at"]) for replay in catalog]
        self.fonts = {
            size: pygame.font.Font(None, size) for size in (18, 20, 22, 24, 29, 34, 39)
        }
        self.menu = False
        self.cursor = 0
        self.scroll = 0
        self.dragging = False

    def text(self, surface, label, x, y, size=24, color=TEXT, width=None):
        font = self.fonts[size]
        if width is not None and font.size(label)[0] > width:
            while label and font.size(label + "…")[0] > width:
                label = label[:-1]
            label += "…"
        surface.blit(font.render(label, True, color), (x, y))

    @property
    def menu_rect(self):
        return pygame.Rect(
            28, 138, 984, min(MENU_ROWS, len(self.player.catalog)) * MENU_HEIGHT + 12
        )

    def move_cursor(self, index):
        self.cursor = max(0, min(index, len(self.player.catalog) - 1))
        if self.cursor < self.scroll:
            self.scroll = self.cursor
        if self.cursor >= self.scroll + MENU_ROWS:
            self.scroll = self.cursor - MENU_ROWS + 1

    def toggle_menu(self):
        self.menu = not self.menu
        if self.menu:
            self.move_cursor(self.player.selected)

    def select(self, index):
        self.player.select(index)
        self.menu = False

    def seek_at(self, x):
        y = (x - TIMELINE.left) / TIMELINE.width
        self.player.seek(round(y * self.player.end))

    def key(self, key):
        if not self.player.catalog:
            return key != pygame.K_ESCAPE
        if self.menu:
            if key in (pygame.K_ESCAPE, pygame.K_TAB):
                self.menu = False
            elif key == pygame.K_UP:
                self.move_cursor(self.cursor - 1)
            elif key == pygame.K_DOWN:
                self.move_cursor(self.cursor + 1)
            elif key == pygame.K_PAGEUP:
                self.move_cursor(self.cursor - MENU_ROWS)
            elif key == pygame.K_PAGEDOWN:
                self.move_cursor(self.cursor + MENU_ROWS)
            elif key == pygame.K_HOME:
                self.move_cursor(0)
            elif key == pygame.K_END:
                self.move_cursor(len(self.player.catalog) - 1)
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.select(self.cursor)
            return True
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_TAB:
            self.toggle_menu()
        elif key == pygame.K_SPACE:
            self.player.toggle()
        elif key == pygame.K_LEFT:
            self.player.seek(self.player.index - 1)
        elif key == pygame.K_RIGHT:
            self.player.seek(self.player.index + 1)
        elif key in (pygame.K_HOME, pygame.K_r):
            self.player.seek(0)
        elif key == pygame.K_END:
            self.player.seek(self.player.end)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.player.set_rate(-1)
        elif key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.player.set_rate(1)
        return True

    def click(self, point):
        if not self.player.catalog:
            return
        if SELECTOR.collidepoint(point):
            self.toggle_menu()
            return
        if self.menu:
            if self.menu_rect.collidepoint(point):
                row = int((point[1] - self.menu_rect.top - 6) // MENU_HEIGHT)
                index = self.scroll + row
                if 0 <= row < MENU_ROWS and index < len(self.player.catalog):
                    self.select(index)
            else:
                self.menu = False
            return
        if TIMELINE.inflate(0, 14).collidepoint(point):
            self.dragging = True
            self.seek_at(point[0])
            return
        actions = {
            "restart": lambda: self.player.seek(0),
            "previous": lambda: self.player.seek(self.player.index - 1),
            "play": self.player.toggle,
            "next": lambda: self.player.seek(self.player.index + 1),
            "slower": lambda: self.player.set_rate(-1),
            "faster": lambda: self.player.set_rate(1),
        }
        for name, control in BUTTONS.items():
            if control.collidepoint(point):
                actions[name]()
                return

    def wheel(self, delta):
        if self.menu:
            self.scroll = max(
                0, min(self.scroll - delta, len(self.player.catalog) - MENU_ROWS)
            )
            if not self.scroll <= self.cursor < self.scroll + MENU_ROWS:
                self.cursor = self.scroll

    def block(self, surface, rect, color):
        pygame.draw.rect(surface, color, rect, border_radius=3)
        top = tuple((3 * channel + 255) // 4 for channel in color)
        pygame.draw.line(
            surface, top, (rect.x + 2, rect.y + 1), (rect.right - 3, rect.y + 1)
        )

    def piece(self, surface, x, y, kind):
        area = pygame.Rect(x, y, 90, 73)
        pygame.draw.rect(surface, BLACK, area, border_radius=8)
        if not kind:
            self.text(surface, "Empty", x + 22, y + 26, 20, MUTED)
            return
        mask = PIECE_DISPLAY[kind]
        shape = [(row, col) for row in range(4) for col in range(5) if mask[row, col]]
        left = min(col for _, col in shape)
        right = max(col for _, col in shape)
        top = min(row for row, _ in shape)
        bottom = max(row for row, _ in shape)
        ox, oy = (
            x + (90 - 12 * (right - left + 1)) // 2,
            y + (56 - 12 * (bottom - top + 1)) // 2,
        )
        for row, col in shape:
            rect = pygame.Rect(ox + (col - left) * 12, oy + (row - top) * 12, 11, 11)
            self.block(surface, rect, COLORS[kind])
        self.text(surface, NAMES[kind], x + 41, y + 52, 20, MUTED)

    def draw_board(self, surface):
        frame = self.player.frame
        outer = pygame.Rect(28, 149, 547, 552)
        pygame.draw.rect(surface, PANEL, outer, border_radius=13)
        board = pygame.Rect(168, 161, 220, 528)
        pygame.draw.rect(surface, BLACK, board)
        for row, cells in enumerate(frame["rows"]):
            for col, cell in enumerate(cells):
                rect = pygame.Rect(
                    board.x + col * 22 + 1, board.y + row * 22 + 1, 20, 20
                )
                if cell == "0":
                    pygame.draw.rect(surface, (14, 21, 32), rect)
                else:
                    self.block(surface, rect, COLORS[int(cell)])
        pygame.draw.rect(surface, BORDER, board, 1)
        pygame.draw.line(
            surface, BORDER, (board.x, board.y + 88), (board.right - 1, board.y + 88)
        )
        active, hold, *preview = frame["pieces"]
        self.text(surface, "Hold", 51, 178, 24, MUTED)
        self.piece(surface, 51, 202, hold)
        self.text(surface, "Active", 51, 311, 24, MUTED)
        self.piece(surface, 51, 335, active)
        self.text(surface, "Next five", 429, 178, 24, MUTED)
        for i, kind in enumerate(preview):
            self.piece(surface, 429, 202 + i * 86, kind)

    def draw_score(self, surface):
        p = self.player
        frame, replay = p.frame, p.replay
        pygame.draw.rect(surface, PANEL, (590, 149, 422, 552), border_radius=13)
        self.draw_attack_rates(surface)
        self.text(surface, "Replay progress", 608, 367, 29)
        rows = (
            (
                "Generated attack so far",
                f"{frame['attack'] - replay['frames'][0]['attack']:,}",
            ),
            (
                "Current B2B bank",
                str(frame["bank"]) if frame["bank"] >= 0 else "Inactive",
            ),
            ("Payable bank now", f"{payable(frame):,}"),
            ("Clear streak", str(max(0, frame["combo"] + 1))),
        )
        for i, (name, value) in enumerate(rows):
            y = 394 + 21 * i
            self.text(surface, name, 608, y, 22, MUTED)
            self.right_text(surface, value, 993, y, 22)

        pygame.draw.line(surface, BORDER, (608, 478), (994, 478))
        self.text(surface, "Last clear", 608, 484, 24)
        last = self.clears[p.selected][p.index]
        if last is None:
            info = "No lines cleared yet"
        else:
            cleared = replay["frames"][last]
            lines = cleared["lines"]
            label = "line" if lines == 1 else "lines"
            info = f"Lock {last:,}   ·   {lines} {label}   ·   +{cleared['last_attack']} attack"
        self.text(surface, info, 608, 510, 22, MUTED)
        if last is not None and cleared.get("combo_uplift"):
            self.text(
                surface, f"+{cleared['combo_uplift']} from combo", 608, 535, 22, ACCENT
            )

        self.text(surface, "Last inputs", 608, 567, 24)
        inputs = [KEYS.get(key, str(key)) for key in frame["keys"]]
        for i, line in enumerate(self.wrap(inputs or ["No placement yet"], 385, 20)):
            self.text(surface, line, 608, 593 + i * 20, 20, MUTED)

    def right_text(self, surface, label, right, y, size=24, color=TEXT):
        self.text(
            surface, label, right - self.fonts[size].size(label)[0], y, size, color
        )

    def draw_attack_rates(self, surface):
        player = self.player
        replay = player.replay
        cohort = replay.get("cohort_totals")
        cohort_locks = cohort["locks"] if cohort else 0
        cohort_rates = (
            attack_rates(cohort["generated"], cohort["payable"], cohort_locks)
            if cohort_locks
            else AttackRates(total=replay.get("cohort_app"))
        )
        columns = (
            (823, "Current", player.index, player.rates_at(player.index)),
            (899, "Final", player.end, player.rates_at(player.end)),
            (978, "Cohort", cohort_locks or None, cohort_rates),
        )
        pygame.draw.rect(surface, CONTROL, (608, 166, 386, 189), border_radius=8)
        self.text(surface, "Attack per locked piece", 621, 178, 24)
        for right, title, locks, rates in columns:
            unit = "lock" if locks == 1 else "locks"
            denominator = f"{locks:,} {unit}" if locks is not None else "–"
            self.right_text(surface, title, right, 209, 22)
            self.right_text(surface, denominator, right, 229, 18, MUTED)
            self.right_text(surface, app_text(rates.generated), right, 254, 24)
            self.right_text(surface, app_text(rates.payable_b2b), right, 278, 24)
            self.right_text(surface, app_text(rates.total), right, 302, 24, ACCENT)
        self.text(surface, "Generated attack", 621, 254, 22, MUTED)
        self.text(surface, "Still-payable B2B", 621, 278, 22, MUTED)
        self.text(surface, "Total APP", 621, 302, 22)

        survivors = replay.get("cohort_survivors")
        if survivors is not None:
            note = f"Cohort · {survivors}/{replay['cohort_games']} survived"
        elif cohort_rates.total is not None:
            note = f"Cohort · {replay['cohort_games']:,} games"
        else:
            note = "No cohort result"
        self.text(surface, note, 621, 329, 20, MUTED)

    def wrap(self, labels, width, size):
        font = self.fonts[size]
        lines, line = [], ""
        for word in labels:
            candidate = f"{line}  ·  {word}" if line else word
            if line and font.size(candidate)[0] > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        return [*lines, line]

    def draw_menu(self, surface, point):
        area = self.menu_rect
        shadow = area.move(0, 6)
        pygame.draw.rect(surface, BLACK, shadow, border_radius=10)
        pygame.draw.rect(surface, CONTROL, area, border_radius=10)
        pygame.draw.rect(surface, BORDER, area, 1, border_radius=10)
        listings = self.player.catalog[self.scroll : self.scroll + MENU_ROWS]
        for i, replay in enumerate(listings):
            index = self.scroll + i
            row = pygame.Rect(
                area.x + 6, area.y + 6 + i * MENU_HEIGHT, area.width - 20, MENU_HEIGHT
            )
            if index == self.cursor or row.collidepoint(point):
                pygame.draw.rect(surface, BORDER, row, border_radius=6)
            label, color = SOURCE[replay["category"]]
            self.text(
                surface, replay_title(replay), row.x + 10, row.y + 8, 24, width=630
            )
            rates = replay_rates(replay, replay["locks"])
            detail = (
                f"{label}  ·  {app_text(rates.generated)} generated + "
                f"{app_text(rates.payable_b2b)} banked  ·  "
                f"{app_text(rates.total)} total APP  ·  {replay['locks']:,} locks"
            )
            self.text(surface, detail, row.x + 10, row.y + 27, 18, color, width=630)
            self.text(
                surface, self.stamps[index], row.right - 299, row.y + 13, 22, MUTED
            )
        count = len(self.player.catalog)
        if count > MENU_ROWS:
            track = area.inflate(-10, -12)
            thumb = max(18, track.height * MENU_ROWS // count)
            y = track.y + round(
                (track.height - thumb) * self.scroll / (count - MENU_ROWS)
            )
            pygame.draw.rect(
                surface, MUTED, (area.right - 9, y, 3, thumb), border_radius=2
            )

    def draw_controls(self, surface, point):
        p = self.player
        pygame.draw.rect(surface, CONTROL, TIMELINE, border_radius=5)
        advance = TIMELINE.width * p.index / max(p.end, 1)
        if advance:
            pygame.draw.rect(
                surface,
                ACCENT,
                (TIMELINE.x, TIMELINE.y, int(advance), TIMELINE.height),
                border_radius=5,
            )
        pygame.draw.circle(
            surface, ACCENT, (TIMELINE.x + round(advance), TIMELINE.centery), 7
        )
        self.text(surface, f"Lock {p.index:,} / {p.end:,}", 850, 713, 24)
        labels = {
            "restart": "Restart",
            "previous": "Step back",
            "play": "Pause" if p.playing else "Play",
            "next": "Step forward",
            "slower": "−",
            "faster": "+",
        }
        for name, rect in BUTTONS.items():
            color = (
                ACCENT
                if name == "play"
                else BORDER
                if rect.collidepoint(point)
                else CONTROL
            )
            pygame.draw.rect(surface, color, rect, border_radius=7)
            label = self.fonts[22].render(
                labels[name], True, BLACK if name == "play" else TEXT
            )
            surface.blit(label, label.get_rect(center=rect.center))
        self.text(surface, f"Speed {RATES[p.rate]:g}×", 885, 757, 20, MUTED)
        self.text(
            surface,
            "Space  play    Left/Right  step    Tab  replays",
            539,
            757,
            18,
            MUTED,
        )

    def draw(self, surface, point):
        surface.fill(BACKGROUND)
        self.text(surface, "QTris replay gallery", 28, 20, 39)
        if not self.player.catalog:
            self.text(surface, "No archived replays available", 28, 96, 29, MUTED)
            return
        p = self.player
        label, color = SOURCE[p.replay["category"]]
        pill = pygame.Rect(850, 24, 162, 27)
        pygame.draw.rect(surface, CONTROL, pill, border_radius=7)
        self.text(surface, label, pill.x + 11, pill.y + 5, 20, color)
        pygame.draw.rect(surface, CONTROL, SELECTOR, border_radius=10)
        pygame.draw.rect(
            surface, ACCENT if self.menu else BORDER, SELECTOR, 1, border_radius=10
        )
        self.text(surface, replay_title(p.replay), 42, 82, 29, width=900)
        self.text(
            surface,
            f"{self.stamps[p.selected]}   ·   Seed {p.replay['seed']}",
            42,
            109,
            20,
            MUTED,
        )
        tip = 88 if self.menu else 106
        other = 106 if self.menu else 88
        pygame.draw.polygon(surface, ACCENT, ((977, other), (991, other), (984, tip)))
        self.draw_board(surface)
        self.draw_score(surface)
        self.draw_controls(surface, point)
        if self.menu:
            self.draw_menu(surface, point)


def viewport(size):
    width, height = size
    scale = min(width / WIDTH, height / HEIGHT)
    w, h = max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale))
    return pygame.Rect((width - w) // 2, (height - h) // 2, w, h)


def logical_point(point, view):
    return (
        (point[0] - view.x) * WIDTH / view.width,
        (point[1] - view.y) * HEIGHT / view.height,
    )


def main():
    from qtris.demo.replay_archive import load_catalog

    catalog = load_catalog()
    pygame.display.init()
    pygame.font.init()
    try:
        window = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption("QTris replay gallery")
        canvas = pygame.Surface((WIDTH, HEIGHT)).convert()
        gallery = Gallery(catalog)
        clock = pygame.time.Clock()
        while True:
            elapsed = clock.tick(60) / 1000
            view = viewport(window.get_size())
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN and not gallery.key(event.key):
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    gallery.click(logical_point(event.pos, view))
                if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    gallery.dragging = False
                if event.type == pygame.MOUSEMOTION and gallery.dragging:
                    gallery.seek_at(logical_point(event.pos, view)[0])
                if event.type == pygame.MOUSEWHEEL:
                    gallery.wheel(event.y)
            gallery.player.advance(elapsed)
            gallery.draw(canvas, logical_point(pygame.mouse.get_pos(), view))
            window.fill(BLACK)
            image = (
                canvas
                if view.size == canvas.get_size()
                else pygame.transform.smoothscale(canvas, view.size)
            )
            window.blit(image, view)
            pygame.display.flip()
    finally:
        pygame.quit()
