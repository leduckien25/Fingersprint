"""Extract features from 1 fingerprint image file -> <image_name>.json at project root."""

from __future__ import annotations

import sys
from pathlib import Path

from fingerprint_extractor.cli import main

# Paste đường dẫn ảnh vân tay cần trích xuất vào đây rồi chạy `python extract.py`
IMAGE_PATH = r"Fingerprint_Req1_1050\114__F_Left_index_finger.BMP"


def _default_argv() -> list[str]:
    root_dir = Path(__file__).resolve().parent
    raw_path = IMAGE_PATH.strip().strip('"').strip("'")
    img_path = Path(raw_path)
    if not img_path.is_absolute() and not img_path.exists():
        img_path = root_dir / img_path
    out_path = root_dir / f"{img_path.stem}.json"
    return [str(img_path), "-o", str(out_path)]


if __name__ == "__main__":
    argv = sys.argv[1:] if len(sys.argv) > 1 else _default_argv()
    raise SystemExit(main(argv))
