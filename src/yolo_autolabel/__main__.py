"""Allow running ``python -m yolo_autolabel``."""

from __future__ import annotations

import sys

from yolo_autolabel.cli import main

if __name__ == "__main__":
    sys.exit(main())
