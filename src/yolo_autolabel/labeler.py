"""YOLO automatic labeling and dataset export utilities."""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import yaml

from yolo_autolabel.utils import ensure_dir


@dataclass(frozen=True)
class AutoLabelResult:
    """Summary returned by :func:`auto_label`."""

    images_processed: int
    labels_written: int
    total_detections: int
    output_dir: Path
    yaml_path: Optional[Path]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_xywh(
    boxes_xywh: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
) -> List[List[float]]:
    """Normalize ``[x_center, y_center, width, height]`` pixel boxes to ``[0, 1]``."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({image_width}, {image_height})"
        )

    normalized: List[List[float]] = []
    for box in boxes_xywh:
        x_center, y_center, width, height = box[:4]
        normalized.append(
            [
                _clamp01(x_center / image_width),
                _clamp01(y_center / image_height),
                _clamp01(width / image_width),
                _clamp01(height / image_height),
            ]
        )
    return normalized


def format_yolo_line(
    class_id: int,
    box_xywhn: Sequence[float],
    confidence: Optional[float] = None,
) -> str:
    """Format a single YOLO annotation line."""
    x_c, y_c, w, h = (_clamp01(v) for v in box_xywhn[:4])
    base = f"{int(class_id)} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}"
    if confidence is not None:
        return f"{base} {confidence:.6f}"
    return base


def write_yolo_labels(
    label_path: Path,
    class_ids: Sequence[int],
    boxes_xywhn: Sequence[Sequence[float]],
    confidences: Optional[Sequence[float]] = None,
) -> None:
    """Write normalized YOLO labels to ``label_path``."""
    ensure_dir(label_path.parent)
    lines: List[str] = []
    if confidences is not None:
        for cls_id, box, conf in zip(class_ids, boxes_xywhn, confidences):
            lines.append(format_yolo_line(cls_id, box, confidence=conf))
    else:
        for cls_id, box in zip(class_ids, boxes_xywhn):
            lines.append(format_yolo_line(cls_id, box))

    content = "\n".join(lines) + ("\n" if lines else "")
    label_path.write_text(content, encoding="utf-8")


def _extract_normalized_boxes(result: Any) -> List[List[float]]:
    """Extract normalized ``xywhn`` boxes from an Ultralytics Result object."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    if hasattr(boxes, "xywhn") and boxes.xywhn is not None:
        return [[_clamp01(v) for v in row] for row in boxes.xywhn.tolist()]

    orig_h, orig_w = result.orig_shape[:2]
    return normalize_xywh(boxes.xywh.tolist(), image_width=int(orig_w), image_height=int(orig_h))


def _write_data_yaml(
    output_dir: Path,
    names: Dict[int, str],
    has_val_split: bool,
) -> Path:
    yaml_path = output_dir / "data.yaml"
    payload: Dict[str, Any] = {
        "path": str(output_dir.resolve()),
        "train": "images/train" if has_val_split else "images",
        "val": "images/val" if has_val_split else "images",
        "names": {int(k): str(v) for k, v in sorted(names.items())},
    }
    yaml_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return yaml_path


def _default_model_factory(model_path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(model_path)


def auto_label(
    model_path: str | Path,
    source: str | Path,
    output_dir: str | Path = "dataset",
    *,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    classes: Optional[List[int]] = None,
    save_conf: bool = False,
    save_empty: bool = False,
    save_visualizations: bool = False,
    copy_images: bool = True,
    val_split: float = 0.0,
    seed: int = 42,
    device: Optional[str] = None,
    model_factory: Optional[Callable[[str], Any]] = None,
) -> AutoLabelResult:
    """Run YOLO inference on ``source`` and export YOLO-format labels (and dataset layout).

    Args:
        model_path: Path or name of the YOLO weights (e.g., ``yolov8n.pt`` or ``best.pt``).
        source: Path to an image, folder of images, or glob pattern.
        output_dir: Destination root directory for labels (and copied images / ``data.yaml``).
        conf: Confidence threshold in ``[0, 1]``.
        iou: NMS IoU threshold in ``[0, 1]``.
        imgsz: Inference image size.
        classes: Optional list of class IDs to keep.
        save_conf: Include confidence score as a 6th column in label ``.txt`` files.
        save_empty: Write empty ``.txt`` files for images with zero detections.
        save_visualizations: Let Ultralytics save annotated prediction images under ``runs/``.
        copy_images: Copy source images into ``output_dir/images`` alongside ``labels/``.
        val_split: Fraction ``[0.0, 0.9]`` of images routed to ``val`` split (creates
            ``images/train``, ``images/val``, ``labels/train``, ``labels/val``).
        seed: Random seed for train/val assignment.
        device: Optional device string (e.g., ``"cpu"``, ``"0"``, ``"mps"``).
        model_factory: Optional callable returning a YOLO-compatible model (used in tests).
    """
    if not 0.0 <= conf <= 1.0:
        raise ValueError(f"conf must be between 0.0 and 1.0, got {conf}")
    if not 0.0 <= iou <= 1.0:
        raise ValueError(f"iou must be between 0.0 and 1.0, got {iou}")
    if not 0.0 <= val_split < 1.0:
        raise ValueError(f"val_split must be in [0.0, 1.0), got {val_split}")

    src_path = Path(source)
    if not src_path.exists():
        raise FileNotFoundError(f"Source path not found: {src_path}")

    out_dir = ensure_dir(output_dir)
    factory = model_factory or _default_model_factory
    model = factory(str(model_path))

    predict_kwargs: Dict[str, Any] = {
        "source": str(src_path),
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "save": save_visualizations,
        "stream": True,
        "verbose": False,
    }
    if classes is not None:
        predict_kwargs["classes"] = classes
    if device is not None:
        predict_kwargs["device"] = device

    rng = random.Random(seed)
    has_val_split = val_split > 0.0
    images_processed = 0
    labels_written = 0
    total_detections = 0

    for result in model.predict(**predict_kwargs):
        images_processed += 1
        img_path = Path(result.path)
        split = ("val" if rng.random() < val_split else "train") if has_val_split else ""

        boxes_xywhn = _extract_normalized_boxes(result)
        num_boxes = len(boxes_xywhn)
        total_detections += num_boxes

        if copy_images and img_path.is_file():
            img_dest_dir = out_dir / "images" / split if split else out_dir / "images"
            ensure_dir(img_dest_dir)
            shutil.copy2(img_path, img_dest_dir / img_path.name)

        if num_boxes == 0 and not save_empty:
            continue

        cls_ids = [int(c) for c in result.boxes.cls.tolist()] if num_boxes else []
        confs = (
            [float(c) for c in result.boxes.conf.tolist()]
            if (save_conf and num_boxes and getattr(result.boxes, "conf", None) is not None)
            else None
        )

        label_dest_dir = out_dir / "labels" / split if split else out_dir / "labels"
        label_file = label_dest_dir / f"{img_path.stem}.txt"
        write_yolo_labels(label_file, cls_ids, boxes_xywhn, confidences=confs)
        labels_written += 1

    yaml_path: Optional[Path] = None
    model_names = getattr(model, "names", None)
    if copy_images and isinstance(model_names, dict) and model_names:
        yaml_path = _write_data_yaml(out_dir, model_names, has_val_split=has_val_split)

    return AutoLabelResult(
        images_processed=images_processed,
        labels_written=labels_written,
        total_detections=total_detections,
        output_dir=out_dir,
        yaml_path=yaml_path,
    )
