# YOLOv8-Autolabel

[![CI](https://github.com/pelinsusaglam/YOLOv8-Autolabel/actions/workflows/ci.yml/badge.svg)](https://github.com/pelinsusaglam/YOLOv8-Autolabel/actions/workflows/ci.yml)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, modular CLI toolkit for preparing computer vision datasets and automatically generating YOLO-format labels using [Ultralytics](https://github.com/ultralytics/ultralytics) models (YOLOv8, YOLO11, and custom `.pt` weights).

## Features

- **Automatic YOLO Labeling (`label`)**: Run inference with any Ultralytics model, export normalized `xywh` `.txt` labels matched directly to source image stems, optionally split into `train`/`val`, and generate a ready-to-train `data.yaml`.
- **Video Frame Extraction (`extract-frames`)**: Extract frames from videos at configurable time intervals with frame caps and safe FPS handling.
- **Image Resizing (`resize`)**: Resize image directories using aspect-ratio-preserving **letterbox** padding or **stretch** mode with automatic EXIF orientation handling.
- **Gaussian Blurring (`blur`)**: Batch-apply Gaussian blur for augmentation or preprocessing.
- **Safe Sequential Renaming (`rename`)**: Collision-free two-phase sequential renaming (`000001.jpg`, `000002.jpg`, ...) with `--dry-run` preview.
- **Interactive ROI Selection (`roi`)**: Draw polygonal Regions of Interest on images or videos (pure OpenCV, no `imutils` required) and export both pixel and normalized coordinates to JSON alongside an annotated PNG.

## Installation

```bash
git clone https://github.com/pelinsusaglam/YOLOv8-Autolabel.git
cd YOLOv8-Autolabel

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -e .
```

For development (testing and linting):

```bash
pip install -e ".[dev]"
```

## Quick Start

### 1. Extract frames from a video

```bash
yolo-autolabel extract-frames \
  --video campus.mp4 \
  --output extracted_frames \
  --interval 2.0 \
  --format png
```

### 2. Preprocess images (optional)

Resize images to `640x640` with letterbox padding:

```bash
yolo-autolabel resize \
  --input extracted_frames \
  --output prepared_images \
  --width 640 \
  --height 640 \
  --mode letterbox
```

Safely rename images sequentially (preview first with `--dry-run`):

```bash
yolo-autolabel rename --directory prepared_images --digits 6 --dry-run
yolo-autolabel rename --directory prepared_images --digits 6
```

Apply Gaussian blur:

```bash
yolo-autolabel blur --input prepared_images --output blurred_images --radius 2.0
```

### 3. Auto-label and export a YOLO dataset

```bash
yolo-autolabel label \
  --model yolov8n.pt \
  --source prepared_images \
  --output dataset \
  --conf 0.30 \
  --val-split 0.2
```

This produces a training-ready YOLO directory structure:

```text
dataset/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Use `--no-copy-images` if you only want `.txt` label files without copying images, `--save-conf` to include confidence scores as a 6th column, or `--save-empty` to keep empty `.txt` files for negative samples.

### 4. Select a Region of Interest (ROI)

```bash
yolo-autolabel roi --source campus.mp4 --output-json roi.json --output-image roi.png
```

Window controls:
- **Left-click**: add polygon point
- **Right-click / `u`**: undo last point
- **`c`**: clear all points
- **`Space`**: pause / resume video playback
- **`s` / `Enter`**: save `roi.json` & `roi.png` and exit
- **`q` / `Esc`**: quit without saving

## Python API

All core utilities are also importable from `yolo_autolabel`:

```python
from yolo_autolabel import auto_label, extract_frames, resize_images

extract_frames("video.mp4", "frames/", interval_seconds=1.5)
resize_images("frames/", "resized/", size=(640, 640), mode="letterbox")
summary = auto_label("yolov8n.pt", "resized/", output_dir="dataset", val_split=0.2)
print(summary)
```

## Project Structure

```text
YOLOv8-Autolabel/
├── .github/workflows/ci.yml
├── src/yolo_autolabel/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── frames.py
│   ├── labeler.py
│   ├── preprocess.py
│   ├── roi.py
│   └── utils.py
├── tests/
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Development

```bash
pytest
ruff check src tests
```

## License

This project is licensed under the [MIT License](LICENSE).
