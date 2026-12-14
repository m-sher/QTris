"""Shared utility functions for Tetris demos."""

from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile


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
