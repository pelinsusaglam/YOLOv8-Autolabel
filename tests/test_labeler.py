"""Tests for YOLO label formatting, normalization, and auto_label export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml
from PIL import Image

from yolo_autolabel.labeler import auto_label, format_yolo_line, normalize_xywh


class _FakeTensor:
    def __init__(self, data: List[Any]) -> None:
        self._data = data

    def tolist(self) -> List[Any]:
        return self._data


class _FakeBoxes:
    def __init__(self, xywhn: List[List[float]], cls: List[int], conf: List[float]) -> None:
        self.xywhn = _FakeTensor(xywhn)
        self.cls = _FakeTensor(cls)
        self.conf = _FakeTensor(conf)

    def __len__(self) -> int:
        return len(self.cls.tolist())


class _FakeResult:
    def __init__(
        self,
        path: Path,
        orig_shape: tuple[int, int],
        xywhn: List[List[float]],
        cls: List[int],
        conf: List[float],
    ) -> None:
        self.path = str(path)
        self.orig_shape = orig_shape
        self.boxes = _FakeBoxes(xywhn, cls, conf)


class _FakeYOLO:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.names: Dict[int, str] = {0: "person", 1: "car"}

    def predict(self, source: str, **kwargs: Any):
        src = Path(source)
        for img_path in sorted(src.iterdir()):
            if img_path.name == "empty.jpg":
                yield _FakeResult(img_path, (480, 640), [], [], [])
            else:
                yield _FakeResult(
                    img_path,
                    (720, 1280),
                    [[0.5, 0.5, 0.25, 0.4]],
                    [1],
                    [0.91],
                )


def test_normalize_xywh_handles_arbitrary_dimensions() -> None:
    boxes = [[640.0, 360.0, 320.0, 180.0]]
    norm = normalize_xywh(boxes, image_width=1280, image_height=720)
    assert norm == [[0.5, 0.5, 0.25, 0.25]]

    with pytest.raises(ValueError):
        normalize_xywh(boxes, image_width=0, image_height=720)


def test_format_yolo_line_with_and_without_conf() -> None:
    assert format_yolo_line(0, [0.5, 0.25, 0.1, 0.2]) == "0 0.500000 0.250000 0.100000 0.200000"
    assert (
        format_yolo_line(2, [0.5, 0.25, 0.1, 0.2], confidence=0.875)
        == "2 0.500000 0.250000 0.100000 0.200000 0.875000"
    )


def test_auto_label_matches_image_stems_and_generates_yaml(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "dataset"
    src_dir.mkdir()

    Image.new("RGB", (1280, 720)).save(src_dir / "street_01.jpg")
    Image.new("RGB", (640, 480)).save(src_dir / "empty.jpg")

    result = auto_label(
        model_path="dummy.pt",
        source=src_dir,
        output_dir=out_dir,
        save_conf=True,
        save_empty=False,
        model_factory=_FakeYOLO,
    )

    assert result.images_processed == 2
    assert result.labels_written == 1
    assert result.total_detections == 1
    assert (out_dir / "images" / "street_01.jpg").exists()
    assert (out_dir / "images" / "empty.jpg").exists()
    assert (out_dir / "labels" / "street_01.txt").exists()
    assert not (out_dir / "labels" / "empty.txt").exists()

    label_text = (out_dir / "labels" / "street_01.txt").read_text(encoding="utf-8").strip()
    assert label_text == "1 0.500000 0.500000 0.250000 0.400000 0.910000"

    assert result.yaml_path is not None
    yaml_data = yaml.safe_load(result.yaml_path.read_text(encoding="utf-8"))
    assert yaml_data["names"] == {0: "person", 1: "car"}
    assert yaml_data["train"] == "images"


def test_auto_label_val_split_layout(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "split_ds"
    src_dir.mkdir()

    for idx in range(6):
        Image.new("RGB", (320, 240)).save(src_dir / f"img_{idx}.jpg")

    result = auto_label(
        model_path="dummy.pt",
        source=src_dir,
        output_dir=out_dir,
        val_split=0.5,
        seed=7,
        model_factory=_FakeYOLO,
    )

    assert result.images_processed == 6
    assert (out_dir / "images" / "train").is_dir()
    assert (out_dir / "images" / "val").is_dir()
    yaml_data = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert yaml_data["train"] == "images/train"
    assert yaml_data["val"] == "images/val"
