"""Trích rút đặc trưng cho TOÀN BỘ ảnh trong một thư mục -> output/<tên_ảnh>.json.

Đầu ra của script này là đầu vào của scripts/import_mongodb.py.

    python scripts/extract_all.py                              # mặc định: ./Fingerprint_Req1_1050
    python scripts/extract_all.py D:/duong/dan/thu_muc_anh -o output
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

try:
    from fingerprint_extractor import extract_features
except ImportError:  # chạy trực tiếp mà chưa cài package (uv sync) -> dùng mã nguồn trong src/
    sys.path.insert(0, str(ROOT_DIR / "src"))
    from fingerprint_extractor import extract_features

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract features for every image in a folder.")
    parser.add_argument(
        "input_dir",
        type=Path,
        nargs="?",
        default=ROOT_DIR / "Fingerprint_Req1_1050",
        help="Thư mục ảnh vân tay (mặc định: ./Fingerprint_Req1_1050).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "output",
        help="Thư mục ghi các file JSON (mặc định: ./output).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)

    if not args.input_dir.is_dir():
        print(f"Không tìm thấy thư mục ảnh: {args.input_dir}", file=sys.stderr)
        return 1
    images = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"Thư mục {args.input_dir} không có ảnh.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, str]] = []
    t0 = time.perf_counter()

    for idx, img in enumerate(images, start=1):
        try:
            payload = {
                "id": img.stem,          # khóa upsert trong import_mongodb.py
                "path": img.name,        # tên file ảnh gốc để hiển thị kết quả Top-5
                **extract_features(img).to_dict(),
            }
            out_file = args.output_dir / f"{img.stem}.json"
            out_file.write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
            )
        except Exception as exc:  # một ảnh lỗi không làm dừng cả lô
            failures.append((img.name, repr(exc)))
        if idx % 100 == 0 or idx == len(images):
            print(f"  {idx}/{len(images)} ảnh...")

    elapsed = time.perf_counter() - t0
    summary = {
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "total_images": len(images),
        "succeeded": len(images) - len(failures),
        "failed": len(failures),
        "failures": [{"file": f, "error": e} for f, e in failures],
        "elapsed_seconds": round(elapsed, 1),
        "ms_per_image": round(1000 * elapsed / len(images), 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
