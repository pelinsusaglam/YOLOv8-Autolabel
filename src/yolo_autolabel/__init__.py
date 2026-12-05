"""YOLOv8-Autolabel: utilities for dataset preparation and automatic YOLO labeling."""

from __future__ import annotations

from yolo_autolabel.frames import extract_frames
from yolo_autolabel.labeler import AutoLabelResult, auto_label, normalize_xywh
from yolo_autolabel.preprocess import blur_images, rename_images, resize_image, resize_images

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AutoLabelResult",
    "auto_label",
    "blur_images",
    "extract_frames",
    "normalize_xywh",
    "rename_images",
    "resize_image",
    "resize_images",
]
