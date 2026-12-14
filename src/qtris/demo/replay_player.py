"""Play archived locks and captured RGB frames in a shared Pygame window."""

from dataclasses import dataclass
from pathlib import Path

import pygame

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
    logical_point,
    present,
    viewport,
)
from qtris.demo.utils import FrameStore, save_frames_as_video

WIDTH, HEIGHT = 1040, 800

KEY_ACTIONS = {
    pygame.K_SPACE: "play",
    pygame.K_LEFT: "previous",
    pygame.K_RIGHT: "next",
    pygame.K_HOME: "restart",
    pygame.K_r: "restart",
    pygame.K_END: "end",
    pygame.K_MINUS: "slower",
    pygame.K_KP_MINUS: "slower",
    pygame.K_EQUALS: "faster",
    pygame.K_KP_PLUS: "faster",
}


@dataclass
class Playback:
    length: int
    rates: tuple
    rate: int
    index: int = 0
    playing: bool = False
    remainder: float = 0.0

    @property
    def end(self):
        return max(0, self.length - 1)

    @property
    def speed(self):
        return self.rates[self.rate]

    def seek(self, index):
        self.index = max(0, min(index, self.end))
        self.playing = False
        self.remainder = 0.0

    def toggle(self):
        if self.end:
            if self.index == self.end:
                self.seek(0)
            self.playing = not self.playing

    def advance(self, seconds):
        if self.playing:
            self.remainder += seconds * self.speed
            count = int(self.remainder)
            self.remainder -= count
            self.index = min(self.index + count, self.end)
            if self.index == self.end:
                self.seek(self.end)

    def action(self, name):
        match name:
            case "play":
                self.toggle()
            case "slower":
                self.rate = max(0, self.rate - 1)
            case "faster":
                self.rate = min(self.rate + 1, len(self.rates) - 1)
            case "restart":
                self.seek(0)
            case "previous":
                self.seek(self.index - 1)
            case "next":
                self.seek(self.index + 1)
            case "end":
                self.seek(self.end)


class ReplayView:
    def __init__(self, player, *, height=HEIGHT):
        self.player = player
        self.size = WIDTH, height
        self.timeline = pygame.Rect(28, height - 82, 799, 10)
        self.buttons = {
            name: pygame.Rect(x, height - 54, width, 36)
            for name, x, width in (
                ("restart", 28, 109),
                ("previous", 145, 118),
                ("play", 271, 126),
                ("next", 405, 118),
                ("slower", 839, 40),
                ("faster", 972, 40),
            )
        }
        self.dragging = False
        self.fonts = {
            size: pygame.font.Font(None, size) for size in (18, 20, 22, 24, 29, 34, 39)
        }

    def text(self, surface, label, x, y, size=24, color=TEXT, width=None):
        font = self.fonts[size]
        if width is not None and font.size(label)[0] > width:
            while label and font.size(label + "…")[0] > width:
                label = label[:-1]
            label += "…"
        surface.blit(font.render(label, True, color), (x, y))

    def button(self, surface, rect, label, point, *, primary=False, enabled=True):
        color = ACCENT if primary else BORDER if rect.collidepoint(point) else CONTROL
        pygame.draw.rect(surface, color if enabled else PANEL, rect, border_radius=7)
        ink = BLACK if primary else TEXT
        text = self.fonts[22].render(label, True, ink if enabled else MUTED)
        surface.blit(text, text.get_rect(center=rect.center))

    def seek_at(self, x):
        fraction = (x - self.timeline.left) / self.timeline.width
        self.player.seek(round(fraction * self.player.end))

    def key(self, key):
        if key == pygame.K_ESCAPE:
            return False
        if self.player.end and key in KEY_ACTIONS:
            self.player.action(KEY_ACTIONS[key])
        return True

    def click(self, point):
        if not self.player.end:
            return
        if self.timeline.inflate(16, 14).collidepoint(point):
            self.dragging = True
            self.seek_at(point[0])
            return
        for name, control in self.buttons.items():
            if control.collidepoint(point):
                self.player.action(name)
                return

    def wheel(self, delta):
        pass

    def text_input(self, value):
        pass

    def handle(self, event, view):
        match event.type:
            case pygame.QUIT:
                return False
            case pygame.KEYDOWN:
                return self.key(event.key)
            case pygame.TEXTINPUT:
                self.text_input(event.text)
            case pygame.MOUSEWHEEL:
                self.wheel(event.y)
            case pygame.MOUSEBUTTONDOWN if event.button == 1:
                if view.collidepoint(event.pos):
                    self.click(logical_point(event.pos, view, self.size))
            case pygame.MOUSEBUTTONUP if event.button == 1:
                if self.dragging:
                    self.seek_at(logical_point(event.pos, view, self.size)[0])
                    self.dragging = False
            case pygame.MOUSEMOTION if self.dragging:
                self.seek_at(logical_point(event.pos, view, self.size)[0])
            case pygame.WINDOWFOCUSLOST:
                self.dragging = False
        return True

    def draw_controls(self, surface, point, position, *, unit, markers=()):
        player, track = self.player, self.timeline
        pygame.draw.rect(surface, CONTROL, track, border_radius=5)
        advance = round(track.width * player.index / max(player.end, 1))
        if advance:
            pygame.draw.rect(
                surface,
                ACCENT,
                (track.x, track.y, advance, track.height),
                border_radius=5,
            )
        for index, lane, color in markers:
            x = track.left + round(track.width * index / max(player.end, 1))
            y = track.top - 5 - lane * 4
            pygame.draw.line(surface, color, (x, y), (x, y + 2), 2)
        if player.length:
            pygame.draw.circle(surface, ACCENT, (track.x + advance, track.centery), 7)
        self.text(surface, position, 850, track.y - 5, 24, width=166)
        labels = {
            "restart": "Restart",
            "previous": "Step back",
            "play": "Pause" if player.playing else "Play",
            "next": "Step forward",
            "slower": "−",
            "faster": "+",
        }
        for name, rect in self.buttons.items():
            enabled = player.end > 0
            if name == "slower":
                enabled = enabled and player.rate > 0
            elif name == "faster":
                enabled = enabled and player.rate < len(player.rates) - 1
            self.button(
                surface,
                rect,
                labels[name],
                point,
                primary=name == "play",
                enabled=enabled,
            )
        self.text(
            surface, f"{player.speed:g} {unit}", 885, self.size[1] - 43, 20, MUTED
        )
        self.text(
            surface,
            "Space  play    Left / Right  step",
            539,
            self.size[1] - 43,
            18,
            MUTED,
        )


def run_player(make_view, caption):
    """Run a replay view in a resizable logical viewport."""
    pygame.display.init()
    pygame.font.init()
    try:
        view = make_view()
        desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
        initial = viewport(
            (desktop_width * 9 // 10, desktop_height * 9 // 10), view.size
        )
        scale = min(initial.width, view.size[0]), min(initial.height, view.size[1])
        window = pygame.display.set_mode(scale, pygame.RESIZABLE)
        pygame.display.set_caption(caption)
        canvas = pygame.Surface(view.size).convert()
        clock = pygame.time.Clock()
        previous = None
        while True:
            view.player.advance(clock.tick(60) / 1000)
            events = pygame.event.get()
            for event in events:
                bounds = viewport(window.get_size(), view.size)
                if not view.handle(event, bounds):
                    return
            bounds = viewport(window.get_size(), view.size)
            point = logical_point(pygame.mouse.get_pos(), bounds, view.size)
            state = bounds, point, view.player.index, view.player.playing
            if not events and state == previous:
                continue
            view.draw(canvas, point)
            present(window, canvas, bounds)
            previous = state
    finally:
        pygame.quit()


class Recording(ReplayView):
    def __init__(self, frames, filename):
        self.frames = frames
        self.filename = filename
        height, width = frames[0].shape[:2] if len(frames) else (0, 0)
        width = max(1, width)
        self.capture = pygame.Surface((width, max(1, height)))
        preview_scale = min(1.0, (WIDTH - 56) / width)
        preview_height = round(height * preview_scale)
        super().__init__(
            Playback(len(frames), (1, 5, 10, 15, 30, 45, 60), 4),
            height=max(400, preview_height + 172),
        )
        self.preview = pygame.Rect(0, 0, round(width * preview_scale), preview_height)
        self.preview.center = WIDTH // 2, (self.size[1] - 40) // 2
        self.preview_index = None
        self.preview_image = None
        self.prompt = bool(len(frames))
        self.status = ""
        self.save_button = pygame.Rect(0, 0, 155, 36)
        self.skip_button = self.save_button.copy()
        y = self.size[1] // 2 + 29
        self.save_button.center = WIDTH // 2 - 84, y
        self.skip_button.center = WIDTH // 2 + 84, y

    def save(self):
        try:
            save_frames_as_video(self.frames, self.filename)
        except (OSError, RuntimeError, ValueError) as exc:
            self.status = f"Save failed · {exc}"
        else:
            self.prompt = False
            self.status = f"Saved {Path(self.filename).name}"

    def key(self, key):
        if not self.prompt:
            return super().key(key)
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_y):
            self.save()
        elif key in (pygame.K_ESCAPE, pygame.K_n):
            self.prompt = False
            self.status = ""
        return True

    def click(self, point):
        if not self.prompt:
            super().click(point)
        elif self.save_button.collidepoint(point):
            self.save()
        elif self.skip_button.collidepoint(point):
            self.prompt = False
            self.status = ""

    def draw(self, surface, point):
        surface.fill(BACKGROUND)
        self.text(surface, "Game replay", 28, 22, 39)
        self.text(
            surface, self.status if not self.prompt else "", 540, 34, 20, MUTED, 472
        )
        player = self.player
        index = player.end if self.prompt else player.index
        if player.length:
            if index != self.preview_index:
                pygame.surfarray.blit_array(
                    self.capture, self.frames[index].swapaxes(0, 1)
                )
                self.preview_image = (
                    self.capture
                    if self.capture.get_size() == self.preview.size
                    else pygame.transform.smoothscale(self.capture, self.preview.size)
                )
                self.preview_index = index
            surface.blit(self.preview_image, self.preview)
        else:
            self.text(surface, "No frames were recorded", 28, 88, 29, MUTED)
        self.draw_controls(
            surface,
            point,
            f"Frame {index + 1:,} / {player.length:,}" if player.length else "0 frames",
            unit="fps",
        )
        if self.prompt:
            modal = pygame.Rect(0, 0, 440, 134)
            modal.center = WIDTH // 2, self.size[1] // 2
            pygame.draw.rect(surface, BLACK, modal.move(0, 5), border_radius=12)
            pygame.draw.rect(surface, PANEL, modal, border_radius=12)
            pygame.draw.rect(surface, BORDER, modal, width=1, border_radius=12)
            self.text(surface, "Save replay video?", modal.x + 20, modal.y + 15, 29)
            self.text(
                surface,
                self.status or Path(self.filename).name,
                modal.x + 20,
                modal.y + 47,
                22,
                WARNING if self.status else MUTED,
                modal.width - 40,
            )
            self.button(surface, self.save_button, "Save   Y", point, primary=True)
            self.button(surface, self.skip_button, "Skip   N", point)


def play_recording(frames, filename):
    """Replay captured HWC RGB frames and offer to export the original sequence."""
    try:
        run_player(lambda: Recording(frames, filename), "QTris game replay")
    finally:
        if isinstance(frames, FrameStore):
            frames.close()
