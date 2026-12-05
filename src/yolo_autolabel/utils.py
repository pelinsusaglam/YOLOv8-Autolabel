"""Shared filesystem and image discovery utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if it does not exist and return its Path."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def collect_images(
    directory: str | Path,
    *,
    recursive: bool = False,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> List[Path]:
    """Return sorted image file paths inside ``directory``.

    Raises:
        FileNotFoundError: If ``directory`` does not exist.
        NotADirectoryError: If ``directory`` is not a directory.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {root}")

    allowed = {ext.lower() for ext in extensions}
    iterator = root.rglob("*") if recursive else root.iterdir()
    images = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in allowed
    ]
    return sorted(images)
