"""Tests for the CLI parser and subcommand wiring."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from yolo_autolabel.cli import build_parser, main


def test_cli_resize_and_rename_commands(tmp_path: Path) -> None:
    in_dir = tmp_path / "raw"
    resized_dir = tmp_path / "resized"
    in_dir.mkdir()
    Image.new("RGB", (100, 50), (255, 0, 0)).save(in_dir / "photo_a.png")

    rc = main(["resize", "--input", str(in_dir), "--output", str(resized_dir), "--width", "64", "--height", "64"])
    assert rc == 0
    assert (resized_dir / "photo_a.png").exists()

    rc = main(["rename", "--directory", str(resized_dir), "--digits", "4"])
    assert rc == 0
    assert (resized_dir / "0001.png").exists()


def test_cli_parser_has_all_subcommands() -> None:
    parser = build_parser()
    args = parser.parse_args(["label", "--model", "yolov8n.pt", "--source", "images/"])
    assert args.command == "label"
    assert args.conf == 0.25
