"""Browse and play archived QTris locks without a checkpoint."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pygame

from qtris.demo.constants import PIECE_DISPLAY
from qtris.demo.display import (
    ACCENT,
    BACKGROUND,
    BLACK,
    BORDER,
    CONTROL,
    MUTED,
    PANEL,
    TEXT,
    WARNING,
    draw_cell,
)
from qtris.demo.replay_archive import load_gallery_catalog
from qtris.demo.replay_player import Playback, ReplayView, run_player

NAMES = " IJLOSTZ"
SOURCE = {
    "public": ("Public policy", ACCENT),
    "attention": ("Attention policy", (187, 161, 250)),
    "offline": ("Offline oracle", WARNING),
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

SELECTOR = pygame.Rect(28, 73, 984, 57)
ISSUES_BUTTON = pygame.Rect(673, 20, 162, 36)
MENU_ROWS, MENU_HEIGHT = 7, 45
SEARCH_HEIGHT = 55

MARKERS = (
    ("Clear", (226, 239, 253)),
    ("Incoming", (255, 181, 100)),
    ("Pushed", (240, 129, 158)),
    ("Cancelled", (175, 162, 252)),
)


def recorded_at(value):
    if not value:
        return "Date unavailable"
    return datetime.fromisoformat(value).astimezone().strftime("%b %d, %Y  %H:%M:%S %Z")


def payable(frame):
    bank = frame.get("bank")
    return frame.get("payable", None if bank is None else bank if bank >= 4 else 0)


def app_text(value):
    return f"{value:.3f}" if value is not None else "–"


def count_text(value):
    return f"{value:,}" if value is not None else "–"


def replay_title(replay):
    title = replay.get("title") or "Untitled replay"
    chance = (replay.get("pressure") or {}).get("chance")
    if chance is None:
        return title
    tag = f"{chance * 100:g}% pressure"
    return title if tag in title.casefold() else f"{title}  ·  {tag}"


def source_style(replay):
    return SOURCE.get(replay.get("category"), ("Unknown source", MUTED))


@dataclass(frozen=True)
class AttackRates:
    generated: float | None = None
    payable_b2b: float | None = None
    total: float | None = None


def attack_rates(generated, payable_b2b, locks):
    if not locks:
        return AttackRates()
    return AttackRates(
        generated / locks if generated is not None else None,
        payable_b2b / locks if payable_b2b is not None else None,
        (generated + payable_b2b) / locks
        if generated is not None and payable_b2b is not None
        else None,
    )


def difference(end, start):
    return end - start if end is not None and start is not None else None


def outcome(replay):
    if replay.get("died"):
        return "Died"
    locks = len(replay["frames"]) - 1
    horizon = replay.get("horizon") or replay.get("cap") or replay.get("locks")
    if (
        replay.get("censored")
        or replay.get("completed") is False
        or (horizon is not None and locks < horizon)
    ):
        return "Censored"
    if replay.get("died") is False and (
        replay.get("completed") is True or locks == horizon
    ):
        return "Completed"
    return "Outcome unavailable"


def replay_rates(replay, index):
    frames = replay["frames"]
    first, frame = frames[0], frames[index]
    generated = difference(frame.get("attack"), first.get("attack"))
    credit = None
    if index == len(frames) - 1:
        match outcome(replay):
            case "Died":
                credit = 0
            case "Completed":
                credit = difference(
                    replay.get("terminal_payable", payable(frame)), payable(first)
                )
    return attack_rates(generated, credit, index)


def cohort_rates(replay):
    totals = replay.get("cohort_totals") or {}
    censored = replay.get("cohort_censored")
    rates = attack_rates(
        totals.get("generated"),
        None if censored else totals.get("payable"),
        totals.get("locks"),
    )
    if censored:
        return rates
    total = rates.total if rates.total is not None else replay.get("cohort_app")
    return AttackRates(rates.generated, rates.payable_b2b, total)


def last_clears(frames):
    last = None
    result = []
    for index, frame in enumerate(frames):
        if frame.get("lines", 0):
            last = index
        result.append(last)
    return result


def timeline_markers(frames):
    result = []
    for index, frame in enumerate(frames):
        ledger = frame.get("pressure") or {}
        counts = (
            frame.get("lines"),
            *(ledger.get(key) for key in ("incoming", "pushed", "cancelled")),
        )
        for lane, (count, (_, color)) in enumerate(zip(counts, MARKERS)):
            if count:
                result.append((index, lane, color))
    return result


class BoardReplay(ReplayView):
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
            draw_cell(surface, rect, kind)
        self.text(surface, NAMES[kind], x + 41, y + 52, 20, MUTED)

    def draw_board(self, surface, frame):
        outer = pygame.Rect(28, 149, 547, 552)
        pygame.draw.rect(surface, PANEL, outer, border_radius=13)
        board = pygame.Rect(168, 161, 220, 528)
        pygame.draw.rect(surface, BLACK, board)
        for row, cells in enumerate(frame["rows"]):
            for col, cell in enumerate(cells):
                rect = pygame.Rect(
                    board.x + col * 22 + 1, board.y + row * 22 + 1, 20, 20
                )
                draw_cell(surface, rect, int(cell))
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

    def right_text(self, surface, label, right, y, size=24, color=TEXT):
        self.text(
            surface, label, right - self.fonts[size].size(label)[0], y, size, color
        )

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


class Gallery(BoardReplay):
    def __init__(self, catalog, errors=()):
        length = len(catalog[0]["frames"]) if catalog else 0
        super().__init__(Playback(length, (2, 4, 8, 16, 32, 64), 2))
        self.catalog = catalog
        self.errors = errors
        self.selected = 0
        self.stamps = [recorded_at(replay.get("recorded_at")) for replay in catalog]
        self.search_terms = [
            " ".join(
                (
                    replay_title(replay),
                    stamp,
                    replay.get("recorded_at") or "",
                    str(replay.get("seed", "")),
                    source_style(replay)[0],
                    replay.get("source") or "",
                    (replay.get("pressure") or {}).get("law") or "",
                )
            ).casefold()
            for replay, stamp in zip(catalog, self.stamps)
        ]
        self.menu = False
        self.show_errors = False
        self.error_scroll = 0
        self.query = ""
        self.matches = list(range(len(catalog)))
        self.cursor = self.scroll = 0
        if catalog:
            self.select(0)

    @property
    def replay(self):
        return self.catalog[self.selected]

    @property
    def frame(self):
        return self.replay["frames"][self.player.index]

    @property
    def menu_rect(self):
        rows = max(1, min(MENU_ROWS, len(self.matches)))
        return pygame.Rect(28, 138, 984, SEARCH_HEIGHT + rows * MENU_HEIGHT + 14)

    def move_cursor(self, index):
        self.cursor = max(0, min(index, len(self.matches) - 1))
        self.scroll = max(
            0, min(self.scroll, self.cursor, max(0, len(self.matches) - MENU_ROWS))
        )
        self.scroll = max(self.scroll, self.cursor - MENU_ROWS + 1)

    def filter(self):
        terms = self.query.casefold().split()
        self.matches = [
            index
            for index, text in enumerate(self.search_terms)
            if all(term in text for term in terms)
        ]
        self.cursor = self.scroll = 0

    def toggle_menu(self):
        self.menu = not self.menu
        self.dragging = False
        if self.menu:
            self.show_errors = False
            self.player.seek(self.player.index)
            self.query = ""
            self.filter()
            self.move_cursor(self.selected)
            pygame.key.start_text_input()
        else:
            pygame.key.stop_text_input()

    def select(self, index):
        self.selected = index
        frames = self.replay["frames"]
        self.player.length = len(frames)
        self.player.seek(0)
        self.clears = last_clears(frames)
        self.markers = timeline_markers(frames)
        self.has_pressure = bool(self.replay.get("pressure")) or any(
            frame.get("pressure") is not None for frame in frames
        )
        if self.menu:
            self.toggle_menu()

    def toggle_errors(self):
        if self.menu:
            self.toggle_menu()
        self.show_errors = not self.show_errors
        self.dragging = False
        self.error_scroll = 0
        if self.show_errors:
            self.player.seek(self.player.index)

    def text_input(self, value):
        if self.menu:
            self.query = (self.query + value)[:120]
            self.filter()

    def key(self, key):
        if self.show_errors:
            if key in (pygame.K_ESCAPE, pygame.K_e):
                self.toggle_errors()
            elif key in (pygame.K_UP, pygame.K_DOWN):
                self.wheel(1 if key == pygame.K_UP else -1)
            elif key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                self.wheel(MENU_ROWS if key == pygame.K_PAGEUP else -MENU_ROWS)
            return True
        if self.errors and key == pygame.K_e and not self.menu:
            self.toggle_errors()
        elif self.menu:
            match key:
                case pygame.K_ESCAPE | pygame.K_TAB:
                    self.toggle_menu()
                case pygame.K_BACKSPACE | pygame.K_DELETE:
                    self.query = self.query[:-1] if key == pygame.K_BACKSPACE else ""
                    self.filter()
                case pygame.K_UP:
                    self.move_cursor(self.cursor - 1)
                case pygame.K_DOWN:
                    self.move_cursor(self.cursor + 1)
                case pygame.K_PAGEUP:
                    self.move_cursor(self.cursor - MENU_ROWS)
                case pygame.K_PAGEDOWN:
                    self.move_cursor(self.cursor + MENU_ROWS)
                case pygame.K_HOME:
                    self.move_cursor(0)
                case pygame.K_END:
                    self.move_cursor(len(self.matches) - 1)
                case pygame.K_RETURN | pygame.K_KP_ENTER if self.matches:
                    self.select(self.matches[self.cursor])
        elif self.catalog and key == pygame.K_TAB:
            self.toggle_menu()
        else:
            return super().key(key)
        return True

    def click(self, point):
        if self.errors and ISSUES_BUTTON.collidepoint(point):
            self.toggle_errors()
        elif self.show_errors:
            return
        elif self.catalog and SELECTOR.collidepoint(point):
            self.toggle_menu()
        elif self.menu:
            area = self.menu_rect
            if not area.collidepoint(point):
                self.toggle_menu()
                return
            row = int((point[1] - area.top - SEARCH_HEIGHT) // MENU_HEIGHT)
            if 0 <= row < MENU_ROWS and self.scroll + row < len(self.matches):
                self.select(self.matches[self.scroll + row])
        else:
            super().click(point)

    def wheel(self, delta):
        if self.show_errors:
            self.error_scroll = max(
                0, min(self.error_scroll - delta, len(self.errors) - MENU_ROWS)
            )
        if self.menu:
            self.scroll = max(
                0, min(self.scroll - delta, len(self.matches) - MENU_ROWS)
            )
            if not self.scroll <= self.cursor < self.scroll + MENU_ROWS:
                self.cursor = self.scroll

    def draw_score(self, surface):
        player, frame = self.player, self.frame
        pygame.draw.rect(surface, PANEL, (590, 149, 422, 552), border_radius=13)
        self.draw_attack_rates(surface)
        self.text(surface, "Replay progress", 608, 367, 29)
        result = None
        if player.index == player.end:
            result = outcome(self.replay)
            self.right_text(surface, result, 993, 373, 20, MUTED)
        first = self.replay["frames"][0]
        bank, combo = frame.get("bank"), frame.get("combo")
        potential = "Forfeited" if result == "Died" else count_text(payable(frame))
        delta = difference(payable(frame), payable(first))
        if delta and player.index < player.end:
            potential += f"  ({delta:+,} from start)"
        rows = (
            (
                "Generated attack so far",
                count_text(difference(frame.get("attack"), first.get("attack"))),
            ),
            ("Current B2B bank", "Inactive" if bank == -1 else count_text(bank)),
            ("B2B bank potential", potential),
            ("Clear streak", count_text(None if combo is None else combo + 1)),
        )
        for i, (name, value) in enumerate(rows):
            y = 394 + 21 * i
            self.text(surface, name, 608, y, 22, MUTED)
            self.right_text(surface, value, 993, y, 22)

        pygame.draw.line(surface, BORDER, (608, 478), (994, 478))
        self.text(surface, "Last clear", 608, 484, 24)
        last = self.clears[player.index]
        if last is None:
            info = "No clear recorded"
        else:
            cleared = self.replay["frames"][last]
            lines = cleared["lines"]
            label = "line" if lines == 1 else "lines"
            info = f"Lock {last:,}  ·  {lines} {label}"
            if attack := cleared.get("last_attack"):
                info += f"  ·  +{attack} attack"
            if uplift := cleared.get("combo_uplift"):
                info += f"  ·  {uplift:+} combo"
        self.text(surface, info, 608, 510, 22, MUTED, 385)

        if self.has_pressure:
            ledger = frame.get("pressure") or {}
            counts = (
                f"{count_text(ledger.get(key))} {label}"
                for key, label in (
                    ("incoming", "in"),
                    ("pushed", "pushed"),
                    ("cancelled", "cancelled"),
                    ("pending_after", "pending"),
                )
            )
            self.text(surface, "Pressure", 608, 538, 22)
            self.text(surface, "  ·  ".join(counts), 690, 539, 20, MUTED, 303)
        self.text(surface, "Last inputs", 608, 567, 24)
        raw = frame.get("keys")
        inputs = [KEYS.get(key, str(key)) for key in raw] if raw else []
        empty = "Inputs unavailable" if raw is None else "No placement yet"
        for i, line in enumerate(self.wrap(inputs or [empty], 385, 20)[:3]):
            self.text(surface, line, 608, 593 + i * 20, 20, MUTED, 385)

        legend = MARKERS if self.has_pressure else MARKERS[:1]
        x = 608
        for label, color in legend:
            pygame.draw.circle(surface, color, (x + 4, 681), 3)
            self.text(surface, label, x + 13, 673, 18, MUTED)
            x += self.fonts[18].size(label)[0] + 31

    def draw_attack_rates(self, surface):
        player, replay = self.player, self.replay
        cohort_locks = (replay.get("cohort_totals") or {}).get("locks")
        cohort = cohort_rates(replay)
        columns = (
            (823, "Current", player.index, replay_rates(replay, player.index)),
            (899, "Final", player.end, replay_rates(replay, player.end)),
            (978, "Cohort", cohort_locks, cohort),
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
        self.text(surface, "Bank credit", 621, 278, 22, MUTED)
        self.text(surface, "Total APP", 621, 302, 22)

        survivors, games = replay.get("cohort_survivors"), replay.get("cohort_games")
        if replay.get("cohort_censored"):
            note = "Cohort total censored"
        elif survivors is not None and games is not None:
            note = f"Cohort · {survivors}/{games} survived"
        elif cohort.total is not None:
            note = "Cohort total only" if games is None else f"Cohort · {games:,} games"
        elif games:
            note = f"Cohort · {games:,} games · total unavailable"
        else:
            note = "Cohort result unavailable"
        self.text(surface, note, 621, 329, 20, MUTED)

    def draw_menu(self, surface, point):
        area = self.menu_rect
        pygame.draw.rect(surface, BLACK, area.move(0, 6), border_radius=10)
        pygame.draw.rect(surface, PANEL, area, border_radius=10)
        pygame.draw.rect(surface, BORDER, area, 1, border_radius=10)
        search = pygame.Rect(area.x + 12, area.y + 10, area.width - 24, 34)
        pygame.draw.rect(surface, BLACK, search, border_radius=7)
        pygame.draw.rect(surface, ACCENT, search, 1, border_radius=7)
        self.text(
            surface,
            self.query + "|" if self.query else "Search title, date, seed or source",
            search.x + 12,
            search.y + 8,
            22,
            TEXT if self.query else MUTED,
            search.width - 180,
        )
        self.right_text(
            surface,
            f"{len(self.matches):,} replays",
            search.right - 12,
            search.y + 9,
            20,
            MUTED,
        )
        if not self.matches:
            self.text(
                surface,
                "No replays match this search",
                area.x + 24,
                area.y + 66,
                24,
                MUTED,
            )
        for i, index in enumerate(self.matches[self.scroll : self.scroll + MENU_ROWS]):
            replay = self.catalog[index]
            row = pygame.Rect(
                area.x + 6,
                area.y + SEARCH_HEIGHT + i * MENU_HEIGHT,
                area.width - 20,
                MENU_HEIGHT,
            )
            if i + self.scroll == self.cursor or row.collidepoint(point):
                pygame.draw.rect(surface, BORDER, row, border_radius=6)
            label, color = source_style(replay)
            self.text(
                surface, replay_title(replay), row.x + 10, row.y + 3, 24, width=635
            )
            rates = replay_rates(replay, len(replay["frames"]) - 1)
            detail = (
                f"{label}  ·  {app_text(rates.generated)} generated  ·  "
                f"{app_text(rates.payable_b2b)} bank credit  ·  "
                f"{app_text(rates.total)} total APP"
            )
            self.text(surface, detail, row.x + 10, row.y + 25, 18, color, width=635)
            self.right_text(
                surface, self.stamps[index], row.right - 11, row.y + 13, 22, MUTED
            )
        count = len(self.matches)
        if count > MENU_ROWS:
            track = area.inflate(-10, -12)
            track.top += SEARCH_HEIGHT
            track.height -= SEARCH_HEIGHT
            thumb = max(18, track.height * MENU_ROWS // count)
            y = track.y + round(
                (track.height - thumb) * self.scroll / (count - MENU_ROWS)
            )
            pygame.draw.rect(
                surface, MUTED, (area.right - 9, y, 3, thumb), border_radius=2
            )

    def draw_errors(self, surface):
        area = pygame.Rect(28, 138, 984, 74 + 60 * min(MENU_ROWS, len(self.errors)))
        pygame.draw.rect(surface, BLACK, area.move(0, 6), border_radius=10)
        pygame.draw.rect(surface, PANEL, area, border_radius=10)
        pygame.draw.rect(surface, WARNING, area, width=1, border_radius=10)
        self.text(surface, "Some archives could not be opened", 48, 156, 29)
        self.right_text(surface, "Esc  close   Up / Down  scroll", 990, 164, 20, MUTED)
        for i, (path, reason) in enumerate(
            self.errors[self.error_scroll : self.error_scroll + MENU_ROWS]
        ):
            y = 199 + i * 60
            self.text(surface, str(path), 48, y, 22, width=937)
            self.text(surface, reason, 48, y + 24, 22, WARNING, 937)

    def draw(self, surface, point):
        surface.fill(BACKGROUND)
        self.text(surface, "QTris replay gallery", 28, 20, 39)
        if self.errors:
            label = "archive issue" if len(self.errors) == 1 else "archive issues"
            self.button(surface, ISSUES_BUTTON, f"{len(self.errors)} {label}", point)
        if self.catalog:
            self.draw_replay(surface, point)
        else:
            message = (
                "No playable archives. Open archive issues for details."
                if self.errors
                else "No archived replays available"
            )
            self.text(surface, message, 28, 96, 29, MUTED)
        if self.menu:
            self.draw_menu(surface, point)
        if self.show_errors:
            self.draw_errors(surface)

    def draw_replay(self, surface, point):
        label, color = source_style(self.replay)
        pill = pygame.Rect(850, 24, 162, 27)
        pygame.draw.rect(surface, CONTROL, pill, border_radius=7)
        self.text(surface, label, pill.x + 11, pill.y + 5, 20, color, 140)
        pygame.draw.rect(surface, CONTROL, SELECTOR, border_radius=10)
        pygame.draw.rect(
            surface, ACCENT if self.menu else BORDER, SELECTOR, 1, border_radius=10
        )
        self.text(surface, replay_title(self.replay), 42, 82, 29, width=900)
        seed = self.replay.get("seed")
        self.text(
            surface,
            f"{self.stamps[self.selected]} · Seed {seed if seed is not None else '–'}",
            42,
            109,
            20,
            MUTED,
        )
        self.right_text(surface, "Tab  Library", 992, 94, 20, MUTED)
        self.draw_board(surface, self.frame)
        self.draw_score(surface)
        self.draw_controls(
            surface,
            point,
            f"Lock {self.player.index:,} / {self.player.end:,}",
            unit="locks/s",
            markers=self.markers,
        )


class RawReplay(BoardReplay):
    def __init__(self, filename, mode, frames):
        super().__init__(Playback(len(frames), (1, 2, 4, 8, 16, 32), 3))
        self.filename = filename
        self.mode = mode
        self.frames = frames

    def draw(self, surface, point):
        frame = self.frames[self.player.index]
        surface.fill(BACKGROUND)
        self.text(surface, "TETR.IO recording", 28, 20, 39)
        self.right_text(surface, "Local file  ·  Read only", 1012, 32, 22, ACCENT)
        pygame.draw.rect(surface, CONTROL, SELECTOR, border_radius=10)
        self.text(surface, self.filename, 42, 82, 29, width=940)
        self.text(
            surface,
            "Pre-move snapshot  ·  Board occupancy only  ·  Includes discarded frames",
            42,
            109,
            20,
            MUTED,
        )
        self.draw_board(surface, frame)
        pygame.draw.rect(surface, PANEL, (590, 149, 422, 552), border_radius=13)
        self.text(surface, "Recorded state", 610, 170, 29)
        used = frame.get("used")
        status = "Unconfirmed" if "used" in frame else "Not recorded"
        if used is not None:
            status = "Used" if used else "Discarded"
        rows = (
            ("Mode", self.mode or "Not recorded"),
            ("Game", count_text(frame.get("game"))),
            ("Round", count_text(frame.get("round"))),
            ("Action", status),
            ("B2B bank", count_text(frame["bank"])),
            ("Combo", count_text(frame["combo"])),
            ("Pending garbage", count_text(frame["pending"])),
        )
        for i, (name, value) in enumerate(rows):
            y = 209 + i * 29
            self.text(surface, name, 610, y, 22, MUTED)
            color = WARNING if name == "Action" and used is False else TEXT
            x = max(785, 990 - self.fonts[22].size(value)[0])
            self.text(surface, value, x, y, 22, color, width=205)
        pygame.draw.line(surface, BORDER, (610, 416), (990, 416))
        self.inputs(surface, "Key codes", frame.get("key_sequence"), 433, 3)
        self.inputs(surface, "Converted inputs", frame.get("converted_keys"), 538, 6)
        self.draw_controls(
            surface,
            point,
            f"Frame {self.player.index + 1:,} / {self.player.length:,}",
            unit="fps",
        )

    def inputs(self, surface, title, values, y, limit):
        self.text(surface, title, 610, y, 24, ACCENT)
        if not values:
            label = "Not recorded" if values is None else "Empty"
            self.text(surface, label, 610, y + 28, 22, MUTED)
            return
        lines = self.wrap(map(str, values), 380, 20)
        if len(lines) > limit:
            lines[limit - 1] = "…"
        for i, line in enumerate(lines[:limit]):
            self.text(surface, line, 610, y + 28 + i * 20, 20, width=380)


def main(path: Path | None = None):
    if path is not None:
        from qtris.demo.raw_replay import load_raw_replay

        try:
            mode, frames = load_raw_replay(path)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Cannot open replay {path}: {exc}") from exc
        run_player(lambda: RawReplay(path.name, mode, frames), "QTris recording")
        return
    catalog, errors = load_gallery_catalog()
    run_player(lambda: Gallery(catalog, errors), "QTris replay gallery")
