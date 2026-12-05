"""Command-line interface for yolo-autolabel."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from yolo_autolabel import __version__
from yolo_autolabel.frames import extract_frames
from yolo_autolabel.labeler import auto_label
from yolo_autolabel.preprocess import blur_images, rename_images, resize_images
from yolo_autolabel.roi import select_roi


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="yolo-autolabel",
        description="Toolkit for video frame extraction, image preprocessing, ROI selection, and YOLO auto-labeling.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. label
    label_p = subparsers.add_parser(
        "label",
        help="Run YOLO inference on images and export YOLO-format labels.",
    )
    label_p.add_argument("--model", required=True, help="Path or name of YOLO weights (e.g. yolov8n.pt).")
    label_p.add_argument("--source", required=True, help="Image file or directory to label.")
    label_p.add_argument("--output", default="dataset", help="Output dataset directory (default: dataset).")
    label_p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    label_p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    label_p.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    label_p.add_argument("--classes", type=int, nargs="+", default=None, help="Filter specific class IDs.")
    label_p.add_argument("--save-conf", action="store_true", help="Append confidence scores to label lines.")
    label_p.add_argument("--save-empty", action="store_true", help="Create empty .txt files when no objects are detected.")
    label_p.add_argument("--save-vis", action="store_true", help="Save Ultralytics annotated prediction images.")
    label_p.add_argument("--no-copy-images", action="store_true", help="Only write labels without copying images.")
    label_p.add_argument("--val-split", type=float, default=0.0, help="Validation split ratio in [0, 1) (default: 0.0).")
    label_p.add_argument("--seed", type=int, default=42, help="Random seed for train/val split (default: 42).")
    label_p.add_argument("--device", default=None, help="Inference device (e.g. cpu, 0, mps).")

    # 2. extract-frames
    frames_p = subparsers.add_parser(
        "extract-frames",
        help="Extract frames from a video at fixed time intervals.",
    )
    frames_p.add_argument("--video", required=True, help="Input video file path.")
    frames_p.add_argument("--output", default="extracted_frames", help="Output directory (default: extracted_frames).")
    frames_p.add_argument("--interval", type=float, default=2.0, help="Seconds between saved frames (default: 2.0).")
    frames_p.add_argument("--format", dest="image_format", default="png", help="Output image format (default: png).")
    frames_p.add_argument("--prefix", default="frame", help="Filename prefix (default: frame).")
    frames_p.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to save.")

    # 3. resize
    resize_p = subparsers.add_parser(
        "resize",
        help="Resize images in a directory (letterbox or stretch).",
    )
    resize_p.add_argument("--input", required=True, help="Input directory of images.")
    resize_p.add_argument("--output", required=True, help="Output directory for resized images.")
    resize_p.add_argument("--width", type=int, default=640, help="Target width (default: 640).")
    resize_p.add_argument("--height", type=int, default=640, help="Target height (default: 640).")
    resize_p.add_argument(
        "--mode",
        choices=("letterbox", "stretch"),
        default="letterbox",
        help="Resize strategy (default: letterbox).",
    )

    # 4. blur
    blur_p = subparsers.add_parser(
        "blur",
        help="Apply Gaussian blur to images in a directory.",
    )
    blur_p.add_argument("--input", required=True, help="Input directory of images.")
    blur_p.add_argument("--output", required=True, help="Output directory for blurred images.")
    blur_p.add_argument("--radius", type=float, default=2.0, help="Gaussian blur radius (default: 2.0).")

    # 5. rename
    rename_p = subparsers.add_parser(
        "rename",
        help="Safely rename images sequentially (e.g. 000001.jpg).",
    )
    rename_p.add_argument("--directory", required=True, help="Directory containing images to rename.")
    rename_p.add_argument("--start", type=int, default=1, help="Starting index (default: 1).")
    rename_p.add_argument("--digits", type=int, default=6, help="Zero-padding width (default: 6).")
    rename_p.add_argument("--prefix", default="", help="Optional filename prefix.")
    rename_p.add_argument("--keep-case", action="store_true", help="Keep original extension casing.")
    rename_p.add_argument("--dry-run", action="store_true", help="Preview renames without modifying files.")

    # 6. roi
    roi_p = subparsers.add_parser(
        "roi",
        help="Interactively select a polygonal Region of Interest (ROI) on an image or video.",
    )
    roi_p.add_argument("--source", required=True, help="Image or video file path.")
    roi_p.add_argument("--output-json", default="roi.json", help="Output JSON path (default: roi.json).")
    roi_p.add_argument("--output-image", default="roi.png", help="Annotated image path (default: roi.png).")
    roi_p.add_argument("--max-width", type=int, default=1280, help="Max display window width (default: 1280).")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "label":
        result = auto_label(
            model_path=args.model,
            source=args.source,
            output_dir=args.output,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            classes=args.classes,
            save_conf=args.save_conf,
            save_empty=args.save_empty,
            save_visualizations=args.save_vis,
            copy_images=not args.no_copy_images,
            val_split=args.val_split,
            seed=args.seed,
            device=args.device,
        )
        print(
            f"Processed {result.images_processed} image(s), "
            f"wrote {result.labels_written} label file(s) "
            f"({result.total_detections} detection(s)) -> {result.output_dir}"
        )
        if result.yaml_path is not None:
            print(f"Dataset YAML written to {result.yaml_path}")
        return 0

    if args.command == "extract-frames":
        saved = extract_frames(
            video_path=args.video,
            output_dir=args.output,
            interval_seconds=args.interval,
            image_format=args.image_format,
            prefix=args.prefix,
            max_frames=args.max_frames,
        )
        print(f"Saved {len(saved)} frame(s) -> {args.output}")
        return 0

    if args.command == "resize":
        saved = resize_images(
            input_dir=args.input,
            output_dir=args.output,
            size=(args.width, args.height),
            mode=args.mode,
        )
        print(f"Resized {len(saved)} image(s) -> {args.output}")
        return 0

    if args.command == "blur":
        saved = blur_images(
            input_dir=args.input,
            output_dir=args.output,
            radius=args.radius,
        )
        print(f"Blurred {len(saved)} image(s) -> {args.output}")
        return 0

    if args.command == "rename":
        pairs = rename_images(
            directory=args.directory,
            start=args.start,
            digits=args.digits,
            prefix=args.prefix,
            lowercase_ext=not args.keep_case,
            dry_run=args.dry_run,
        )
        action = "Would rename" if args.dry_run else "Renamed"
        for old_path, new_path in pairs:
            print(f"{old_path.name} -> {new_path.name}")
        print(f"{action} {len(pairs)} file(s).")
        return 0

    if args.command == "roi":
        points = select_roi(
            source=args.source,
            output_json=args.output_json,
            output_image=args.output_image,
            max_width=args.max_width,
        )
        if points:
            print(f"Saved {len(points)} ROI point(s) -> {args.output_json}, {args.output_image}")
        else:
            print("ROI selection cancelled without saving.")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
