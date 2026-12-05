"""Interactive Region of Interest (ROI) polygon selection without imutils."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from yolo_autolabel.utils import IMAGE_EXTENSIONS, ensure_dir

Point = Tuple[int, int]


def resize_for_display(
    frame: np.ndarray,
    max_width: int = 1280,
) -> Tuple[np.ndarray, float]:
    """Resize ``frame`` proportionally so its width does not exceed ``max_width``.

    Returns:
        ``(display_frame, scale)`` where ``scale = display_width / original_width``.
    """
    if max_width <= 0:
        raise ValueError(f"max_width must be > 0, got {max_width}")

    height, width = frame.shape[:2]
    if width <= max_width:
        return frame.copy(), 1.0

    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, scale


def scale_point_to_original(point: Point, scale: float) -> Point:
    """Convert a point in display coordinates back to original frame coordinates."""
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    return (int(round(point[0] / scale)), int(round(point[1] / scale)))


def normalize_points(
    points: Sequence[Point],
    width: int,
    height: int,
) -> List[List[float]]:
    """Normalize pixel polygon vertices into ``[0.0, 1.0]`` coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height})")
    return [
        [
            round(max(0.0, min(1.0, x / width)), 6),
            round(max(0.0, min(1.0, y / height)), 6),
        ]
        for x, y in points
    ]


def draw_roi_overlay(
    frame: np.ndarray,
    points: Sequence[Point],
    *,
    closed: bool = False,
) -> np.ndarray:
    """Return a copy of ``frame`` with ROI vertices and polygon edges drawn."""
    canvas = frame.copy()
    for idx, (x, y) in enumerate(points):
        cv2.circle(canvas, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(
            canvas,
            f"{idx}:({x},{y})",
            (x + 6, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    if len(points) > 1:
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], closed, (0, 255, 0), 2)

    return canvas


def save_roi_json(
    output_path: str | Path,
    points: Sequence[Point],
    image_size: Tuple[int, int],
    *,
    source: Optional[str | Path] = None,
) -> Path:
    """Save original-resolution and normalized ROI polygon points to JSON."""
    out = Path(output_path)
    ensure_dir(out.parent)
    width, height = image_size
    payload: Dict[str, Any] = {
        "source": str(source) if source is not None else None,
        "image_width": width,
        "image_height": height,
        "points": [[int(x), int(y)] for x, y in points],
        "normalized_points": normalize_points(points, width=width, height=height),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def select_roi(
    source: str | Path,
    *,
    output_json: str | Path = "roi.json",
    output_image: str | Path = "roi.png",
    max_width: int = 1280,
) -> List[Point]:
    """Open an interactive OpenCV window to select ROI polygon points on an image or video.

    Controls:
        Left-click: Add vertex
        Right-click / 'u': Undo last vertex
        'c': Clear all vertices
        Space: Pause / resume video playback
        's' or Enter: Save ROI JSON & annotated image and exit
        'q' or Esc: Quit without saving (unless 's' was pressed)
    """
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Source file not found: {src}")

    is_image = src.suffix.lower() in IMAGE_EXTENSIONS
    cap = None if is_image else cv2.VideoCapture(str(src))

    if is_image:
        initial_frame = cv2.imread(str(src))
        if initial_frame is None:
            raise RuntimeError(f"Failed to read image: {src}")
        delay_ms = 20
    else:
        assert cap is not None
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video: {src}")
        ret, initial_frame = cap.read()
        if not ret or initial_frame is None:
            cap.release()
            raise RuntimeError(f"Video contains no readable frames: {src}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        delay_ms = max(1, int(round(1000.0 / fps))) if fps > 0 else 33

    orig_h, orig_w = initial_frame.shape[:2]
    _, scale = resize_for_display(initial_frame, max_width=max_width)
    display_points: List[Point] = []
    current_frame = initial_frame
    paused = False
    saved = False

    window_name = "ROI Selection (L-click: add | R-click/u: undo | Space: pause | s/Enter: save | Esc: quit)"
    cv2.namedWindow(window_name)

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            display_points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and display_points:
            display_points.pop()

    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            if not is_image and not paused:
                assert cap is not None
                ret, next_frame = cap.read()
                if ret and next_frame is not None:
                    current_frame = next_frame
                else:
                    # Pause on the last frame instead of closing before user saves.
                    paused = True

            display_frame, scale = resize_for_display(current_frame, max_width=max_width)
            annotated = draw_roi_overlay(display_frame, display_points)
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord("u") and display_points:
                display_points.pop()
            elif key == ord("c"):
                display_points.clear()
            elif key == ord(" ") and not is_image:
                paused = not paused
            elif key in (13, ord("s")):  # Enter or 's'
                orig_points = [scale_point_to_original(pt, scale) for pt in display_points]
                orig_annotated = draw_roi_overlay(
                    current_frame, orig_points, closed=len(orig_points) > 2
                )
                img_out = Path(output_image)
                ensure_dir(img_out.parent)
                cv2.imwrite(str(img_out), orig_annotated)
                save_roi_json(output_json, orig_points, (orig_w, orig_h), source=src)
                saved = True
                break
            elif key in (27, ord("q")):  # Esc or 'q'
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    if not saved:
        return []
    return [scale_point_to_original(pt, scale) for pt in display_points]
