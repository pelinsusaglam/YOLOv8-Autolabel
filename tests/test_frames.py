"""Tests for video frame extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from yolo_autolabel.frames import extract_frames


def _create_dummy_video(path: Path, *, num_frames: int = 10, fps: float = 5.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (64, 48))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((48, 64, 3), fill_value=(i * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_extract_frames_by_interval(tmp_path: Path) -> None:
    video_path = _create_dummy_video(tmp_path / "sample.mp4", num_frames=10, fps=5.0)
    out_dir = tmp_path / "frames"

    # 5 FPS * 1.0 s = every 5 frames -> frame 0 and frame 5
    saved = extract_frames(video_path, out_dir, interval_seconds=1.0, image_format="png")

    assert len(saved) == 2
    assert all(p.exists() and p.suffix == ".png" for p in saved)
    assert saved[0].name == "frame_000000.png"
    assert saved[1].name == "frame_000005.png"


def test_extract_frames_respects_max_frames(tmp_path: Path) -> None:
    video_path = _create_dummy_video(tmp_path / "sample.mp4", num_frames=10, fps=5.0)
    out_dir = tmp_path / "frames"

    saved = extract_frames(video_path, out_dir, interval_seconds=0.2, max_frames=3)

    assert len(saved) == 3


def test_extract_frames_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "missing.mp4", tmp_path / "out")

    video_path = _create_dummy_video(tmp_path / "sample.mp4", num_frames=3, fps=5.0)
    with pytest.raises(ValueError):
        extract_frames(video_path, tmp_path / "out", interval_seconds=0)
    with pytest.raises(ValueError):
        extract_frames(video_path, tmp_path / "out", image_format="tiff")
