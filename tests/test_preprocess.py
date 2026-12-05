"""Tests for preprocessing utilities (resize, blur, rename)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from yolo_autolabel.preprocess import blur_images, rename_images, resize_image, resize_images


def _write_rgb(path: Path, size: tuple[int, int], color: tuple[int, int, int] = (200, 50, 50)) -> Path:
    img = Image.new("RGB", size, color)
    img.save(path)
    return path


def test_resize_image_letterbox_preserves_aspect_ratio() -> None:
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    resized = resize_image(img, (100, 100), mode="letterbox", pad_color=(0, 0, 0))

    assert resized.size == (100, 100)
    # Top padding bar should remain pad_color; center should be red.
    assert resized.getpixel((50, 5)) == (0, 0, 0)
    assert resized.getpixel((50, 50)) == (255, 0, 0)


def test_resize_image_stretch() -> None:
    img = Image.new("RGB", (200, 100), (10, 20, 30))
    resized = resize_image(img, (64, 64), mode="stretch")
    assert resized.size == (64, 64)


def test_resize_images_directory_converts_rgba_for_jpeg(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    Image.new("RGBA", (80, 40), (255, 0, 0, 128)).save(in_dir / "alpha.png")
    _write_rgb(in_dir / "photo.jpg", (120, 60))

    saved = resize_images(in_dir, out_dir, size=(64, 64))
    assert len(saved) == 2
    for path in saved:
        with Image.open(path) as out_img:
            assert out_img.size == (64, 64)


def test_blur_images(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _write_rgb(in_dir / "a.png", (32, 32))

    saved = blur_images(in_dir, out_dir, radius=2.0)
    assert len(saved) == 1
    assert saved[0].exists()

    with pytest.raises(ValueError):
        blur_images(in_dir, out_dir, radius=-1.0)


def test_rename_images_avoids_overwrite_collisions(tmp_path: Path) -> None:
    # 000001.jpg already exists alongside 000000.jpg; naive os.rename would clobber 000001.jpg.
    p0 = _write_rgb(tmp_path / "000000.jpg", (16, 16), color=(10, 10, 10))
    p1 = _write_rgb(tmp_path / "000001.jpg", (16, 16), color=(200, 200, 200))
    assert p0.exists() and p1.exists()

    pairs = rename_images(tmp_path, start=1, digits=6)
    assert len(pairs) == 2

    with Image.open(tmp_path / "000001.jpg") as img1:
        r1, _, _ = img1.getpixel((8, 8))
    with Image.open(tmp_path / "000002.jpg") as img2:
        r2, _, _ = img2.getpixel((8, 8))

    # Original 000000.jpg (dark) became 000001.jpg; original 000001.jpg (bright) became 000002.jpg.
    assert r1 < 50
    assert r2 > 150


def test_rename_images_dry_run_leaves_files_untouched(tmp_path: Path) -> None:
    orig = _write_rgb(tmp_path / "IMG_99.JPG", (16, 16))
    pairs = rename_images(tmp_path, start=1, digits=4, dry_run=True)

    assert orig.exists()
    assert not (tmp_path / "0001.jpg").exists()
    assert pairs == [(orig, tmp_path / "0001.jpg")]
