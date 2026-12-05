"""Video frame extraction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2

from yolo_autolabel.utils import ensure_dir

SUPPORTED_IMAGE_FORMATS = {"png", "jpg", "jpeg", "bmp", "webp"}


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    interval_seconds: float = 2.0,
    image_format: str = "png",
    prefix: str = "frame",
    max_frames: Optional[int] = None,
) -> List[Path]:
    """Extract frames from a video at fixed time intervals.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory where extracted frames will be written.
        interval_seconds: Seconds between saved frames (must be > 0).
        image_format: Output image extension without leading dot (e.g., ``png`` or ``jpg``).
        prefix: Filename prefix for saved frames.
        max_frames: Optional cap on the number of saved frames.

    Returns:
        List of paths to the saved frame images.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If ``interval_seconds`` <= 0, ``image_format`` is unsupported,
            or ``max_frames`` is <= 0.
        RuntimeError: If the video cannot be opened, reports invalid FPS, or writing fails.
    """
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")
    if interval_seconds <= 0:
        raise ValueError(f"interval_seconds must be > 0, got {interval_seconds}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be > 0, got {max_frames}")

    fmt = image_format.lower().lstrip(".")
    if fmt not in SUPPORTED_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image_format '{image_format}'. "
            f"Choose from: {', '.join(sorted(SUPPORTED_IMAGE_FORMATS))}"
        )

    out_dir = ensure_dir(output_dir)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video file: {src}")

    saved_paths: List[Path] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            raise RuntimeError(f"Video reported invalid FPS ({fps}): {src}")

        frame_step = max(1, round(fps * interval_seconds))
        frame_index = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % frame_step == 0:
                out_path = out_dir / f"{prefix}_{frame_index:06d}.{fmt}"
                if not cv2.imwrite(str(out_path), frame):
                    raise RuntimeError(f"Failed to write frame to {out_path}")
                saved_paths.append(out_path)
                if max_frames is not None and len(saved_paths) >= max_frames:
                    break

            frame_index += 1
    finally:
        cap.release()

    return saved_paths
