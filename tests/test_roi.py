"""Tests for non-GUI ROI geometry and JSON export helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yolo_autolabel.roi import (
    draw_roi_overlay,
    normalize_points,
    resize_for_display,
    save_roi_json,
    scale_point_to_original,
)


def test_resize_for_display_and_scale_back() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    display, scale = resize_for_display(frame, max_width=960)

    assert display.shape[:2] == (540, 960)
    assert scale == 0.5
    assert scale_point_to_original((200, 100), scale) == (400, 200)


def test_normalize_points_and_save_roi_json(tmp_path: Path) -> None:
    pts = [(0, 0), (500, 250), (1000, 500)]
    norm = normalize_points(pts, width=1000, height=500)
    assert norm == [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]

    out_file = save_roi_json(tmp_path / "roi.json", pts, (1000, 500), source="video.mp4")
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["points"] == [[0, 0], [500, 250], [1000, 500]]
    assert data["normalized_points"] == norm
    assert data["image_width"] == 1000


def test_draw_roi_overlay_does_not_mutate_input() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = draw_roi_overlay(frame, [(10, 10), (80, 80)], closed=False)

    assert np.all(frame == 0)
    assert np.any(annotated > 0)
