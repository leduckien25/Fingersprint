"""Tìm 5 ảnh vân tay giống nhất với một ảnh đầu vào, xếp giảm dần theo độ tương đồng.

    python scripts/search.py duong_dan_anh.bmp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
try:
    from fingerprint_extractor.search import (FingerprintSearchEngine, JsonFeatureStore, MongoFeatureStore,
                                              SearchConfig)
except ImportError:
    sys.path.insert(0, str(ROOT_DIR / "src"))
    from fingerprint_extractor.search import (FingerprintSearchEngine, JsonFeatureStore, MongoFeatureStore,
                                              SearchConfig)

from read_mongodb import get_uri  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Tìm 5 ảnh vân tay giống nhất.")
    p.add_argument("image", type=Path, help="Ảnh vân tay đầu vào")
    p.add_argument("--source", choices=["mongo", "json"], default="mongo",
                   help="Nơi đọc đặc trưng: MongoDB (mặc định) hoặc output/*.json")
    p.add_argument("--trace", type=Path, default=None, help="(Tùy chọn) ghi kết quả trung gian ra JSON")
    p.add_argument("--detail", action="store_true", help="In thêm điểm thành phần S_global, S_local, S_orient")
    args = p.parse_args(argv)

    if not args.image.is_file():
        print(f"Không tìm thấy ảnh: {args.image}", file=sys.stderr)
        return 1

    store = JsonFeatureStore(ROOT_DIR / "output") if args.source == "json" else MongoFeatureStore(get_uri())
    result = FingerprintSearchEngine(store, SearchConfig()).search(args.image, with_trace=args.trace is not None)

    print(f"Ảnh đầu vào: {args.image.name}")
    print("5 ảnh giống nhất (độ tương đồng giảm dần):")
    for c in result.results:
        tag = (f"  (S_global {c.s_global:.3f}, S_local {(c.s_local or 0):.3f}, S_orient {c.s_orient:.3f}, "
               f"kiểu {c.pattern_class})") if args.detail else ""
        print(f"  {c.rank}. {c.path:<34} {c.score:.3f}{tag}")

    if args.trace:
        args.trace.write_text(json.dumps({"query": str(args.image), **result.as_dict()},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
