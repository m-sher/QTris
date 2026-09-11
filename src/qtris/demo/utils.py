"""Shared utility functions for Tetris demos."""


def save_frames_as_video(frames, output_path="Demo.mp4", fps=30, playback_fps=5):
    """Write recorded frames to an mp4 video via imageio.

    Each frame is repeated (fps // playback_fps) times to achieve the target
    playback speed.
    """
    import imageio

    writer = imageio.get_writer(output_path, fps=fps)
    repeats = max(1, fps // playback_fps)
    for frame in frames:
        for _ in range(repeats):
            writer.append_data(frame)
    writer.close()
    print(f"Saved {len(frames)} frames to {output_path}", flush=True)
