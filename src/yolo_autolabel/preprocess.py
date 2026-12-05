"""Image preprocessing utilities: resizing, blurring, and safe sequential renaming."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageFilter, ImageOps

from yolo_autolabel.utils import collect_images, ensure_dir

_RESAMPLE_LANCZOS = (
    Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
)


def _save_image_safely(img: Image.Image, target_path: Path) -> None:
    """Save an image, converting RGBA/P modes when writing to JPEG."""
    ext = target_path.suffix.lower()
    to_save = img
    if ext in {".jpg", ".jpeg"} and img.mode not in {"RGB", "L"}:
        to_save = img.convert("RGB")
    to_save.save(target_path)


def resize_image(
    img: Image.Image,
    size: Tuple[int, int] = (640, 640),
    *,
    mode: str = "letterbox",
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> Image.Image:
    """Resize a PIL image to ``size`` using ``letterbox`` or ``stretch`` mode.

    EXIF orientation is applied automatically before resizing.

    Args:
        img: Source PIL image.
        size: Target ``(width, height)`` in pixels.
        mode: ``letterbox`` preserves aspect ratio with padding; ``stretch`` forces exact size.
        pad_color: RGB padding color used in ``letterbox`` mode (defaults to YOLO gray).

    Returns:
        Resized PIL image.
    """
    target_w, target_h = size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target dimensions must be positive, got {size}")
    if mode not in {"letterbox", "stretch"}:
        raise ValueError(f"Invalid resize mode '{mode}'. Choose 'letterbox' or 'stretch'.")

    oriented = ImageOps.exif_transpose(img)
    if oriented is None:
        oriented = img

    if mode == "stretch":
        return oriented.resize((target_w, target_h), _RESAMPLE_LANCZOS)

    src_w, src_h = oriented.size
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, round(src_w * scale))
    new_h = max(1, round(src_h * scale))
    resized = oriented.resize((new_w, new_h), _RESAMPLE_LANCZOS)

    if resized.mode != "RGB":
        resized = resized.convert("RGB")

    canvas = Image.new("RGB", (target_w, target_h), pad_color)
    offset = ((target_w - new_w) // 2, (target_h - new_h) // 2)
    canvas.paste(resized, offset)
    return canvas


def resize_images(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    size: Tuple[int, int] = (640, 640),
    mode: str = "letterbox",
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> List[Path]:
    """Resize all images in ``input_dir`` and save them to ``output_dir``."""
    images = collect_images(input_dir)
    out_dir = ensure_dir(output_dir)
    saved: List[Path] = []

    for src_path in images:
        with Image.open(src_path) as img:
            result = resize_image(img, size=size, mode=mode, pad_color=pad_color)
            target_path = out_dir / src_path.name
            _save_image_safely(result, target_path)
            saved.append(target_path)

    return saved


def blur_images(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    radius: float = 2.0,
) -> List[Path]:
    """Apply Gaussian blur to all images in ``input_dir`` and save to ``output_dir``."""
    if radius < 0:
        raise ValueError(f"Blur radius must be >= 0, got {radius}")

    images = collect_images(input_dir)
    out_dir = ensure_dir(output_dir)
    saved: List[Path] = []

    for src_path in images:
        with Image.open(src_path) as img:
            oriented = ImageOps.exif_transpose(img) or img
            blurred = oriented.filter(ImageFilter.GaussianBlur(radius))
            target_path = out_dir / src_path.name
            _save_image_safely(blurred, target_path)
            saved.append(target_path)

    return saved


def rename_images(
    directory: str | Path,
    *,
    start: int = 1,
    digits: int = 6,
    prefix: str = "",
    lowercase_ext: bool = True,
    dry_run: bool = False,
) -> List[Tuple[Path, Path]]:
    """Sequentially rename images in ``directory`` without overwriting existing files.

    Uses a two-phase temporary rename so overlapping names (e.g., ``000001.jpg`` and
    ``000002.jpg`` shifting indices) are never clobbered.

    Returns:
        List of ``(old_path, new_path)`` pairs in execution order.
    """
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")
    if digits <= 0:
        raise ValueError(f"digits must be > 0, got {digits}")

    root = Path(directory)
    images = collect_images(root)

    planned: List[Tuple[Path, Path]] = []
    source_set = set(images)
    for idx, src_path in enumerate(images, start=start):
        ext = src_path.suffix.lower() if lowercase_ext else src_path.suffix
        dst_path = root / f"{prefix}{idx:0{digits}d}{ext}"
        planned.append((src_path, dst_path))

    # Guard against colliding with a non-image or untracked file at destination.
    for _, dst_path in planned:
        if dst_path.exists() and dst_path not in source_set:
            raise FileExistsError(
                f"Destination already exists and is not part of rename set: {dst_path}"
            )

    if dry_run:
        return planned

    # Phase 1: move changed files to unique temporary names to avoid collisions.
    token = uuid.uuid4().hex[:8]
    staged: List[Tuple[Path, Path]] = []
    for i, (src_path, dst_path) in enumerate(planned):
        if src_path == dst_path:
            continue
        tmp_path = root / f".__tmp_{token}_{i}{dst_path.suffix}"
        src_path.rename(tmp_path)
        staged.append((tmp_path, dst_path))

    # Phase 2: move temporary files to their final destinations.
    for tmp_path, dst_path in staged:
        tmp_path.rename(dst_path)

    return planned
