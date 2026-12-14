"""Shared utility functions for Tetris demos."""

import zlib
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np
import pygame


class FrameStore:
    """Keep a seekable, lossless recording with only frame offsets in memory."""

    def __init__(self, surface):
        width, height = surface.get_size()
        self.shape = (height, width, 3)
        self._file = TemporaryFile()
        self._offsets = [0]

    def capture(self, surface):
        if surface.get_size() != (self.shape[1], self.shape[0]):
            raise ValueError("Recording dimensions changed")
        encoded = zlib.compress(pygame.image.tobytes(surface, "RGB"), level=1)
        self._file.seek(self._offsets[-1])
        self._file.write(encoded)
        self._offsets.append(self._file.tell())

    def __len__(self):
        return len(self._offsets) - 1

    def __getitem__(self, index):
        index = range(len(self))[index]
        start, end = self._offsets[index : index + 2]
        self._file.seek(start)
        pixels = zlib.decompress(self._file.read(end - start))
        return np.frombuffer(pixels, dtype=np.uint8).reshape(self.shape)

    def close(self):
        self._file.close()


def save_frames_as_video(frames, output_path="Demo.mp4", fps=30, playback_fps=5):
    """Replace the output once the MP4 frame count matches the recording."""
    import imageio
    from imageio_ffmpeg import count_frames_and_secs

    if not len(frames):
        raise ValueError("No recorded frames to save")
    destination = Path(output_path).absolute()
    repeats = max(1, fps // playback_fps)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=".qtris-video-", suffix=".mp4", delete=False
    ) as pending:
        temporary = Path(pending.name)
    try:
        with closing(imageio.get_writer(temporary, fps=fps)) as writer:
            for frame in frames:
                for _ in range(repeats):
                    writer.append_data(frame)
        expected = len(frames) * repeats
        encoded, _ = count_frames_and_secs(temporary)
        if encoded != expected:
            raise ValueError(f"Expected {expected} encoded frames, got {encoded}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
