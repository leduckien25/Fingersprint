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
    p.add_argument("--source", choices=["mongo", "mongodb", "json"], default="mongo",
                   help="Nơi đọc đặc trưng: MongoDB (mặc định) hoặc output/*.json")
    p.add_argument("--fusion", choices=["tiered", "cosine"], default="tiered",
                   help="tiered (mặc định): tầng 1 cosine trường hướng -> 30 ứng viên, tầng 2 trường hướng, minutiae, "
                        "số vân, tam giác bỏ phiếu; cosine: chỉ tầng 1")
    p.add_argument("--n-probe", type=int, default=SearchConfig().n_probe,
                   help="Số cụm gần nhất được truy vấn (mặc định: 3)")
    p.add_argument("--no-clusters", action="store_true",
                   help="Bỏ lọc theo cụm, so với toàn bộ CSDL")
    p.add_argument("--trace", type=Path, default=None, help="(Tùy chọn) ghi kết quả trung gian ra JSON")
    args = p.parse_args(argv)

    if not args.image.is_file():
        print(f"Không tìm thấy ảnh: {args.image}", file=sys.stderr)
        return 1

    store = JsonFeatureStore(ROOT_DIR / "output") if args.source == "json" else MongoFeatureStore(get_uri())
    try:
        cfg = SearchConfig(
            fusion=args.fusion,
            use_clusters=not args.no_clusters,
            n_probe=args.n_probe,
        )
        result = FingerprintSearchEngine(store, cfg).search(args.image, with_trace=args.trace is not None)
    finally:
        if hasattr(store, "close"):
            store.close()

    print(f"Ảnh đầu vào: {args.image.name}")
    if result.clusters:
        cl = result.clusters
        print(f"Tìm theo cụm: dò {len(cl['probed'])}/{cl['k']} cụm gần nhất {cl['probed']}, "
              f"so với {cl['n_searched']}/{cl['n_total']} ảnh")
    else:
        print("So với toàn bộ CSDL")
    if args.fusion == "cosine":
        print("5 ảnh giống nhất (độ tương đồng cosine, giảm dần):")
        for c in result.results:
            print(f"  {c.rank}. {c.path:<34} {c.score:.4f}   cụm {c.cluster_id}")
    else:
        print("5 ảnh giống nhất (độ tương đồng = trung bình phiếu của trường hướng, minutiae, số vân, tam giác; "
              "giảm dần)")
        fmt = {"orientation": ("sim", "{:.3f}"), "pattern_class": ("kiểu vân", "{:g}"), "core": ("core", "{:.1f}px"),
               "delta": ("delta", "{:.1f}px"), "alignment_axis": ("trục", "{:.1f}°"),
               "minutiae": ("S_minu", "{:.3f}"), "ridge_count": ("S_rc", "{:.3f}"), "triangles": ("S_tri", "{:.3f}")}
        for c in result.results:
            vals = "  ".join(f"{fmt[f][0]}=" + ("–" if v is None else fmt[f][1].format(v)) for f, v in c.values.items())
            vt = " ".join(f"{fmt[f][0]}:" + ("–" if v is None else f"{v:.2f}") for f, v in c.votes.items())
            t1 = "" if c.tier1_rank is None else f"  (hạng {c.tier1_rank} ở tầng 1)"
            print(f"  {c.rank}. {c.path:<34} {c.score:.3f}{t1}   cụm {c.cluster_id}")
            print(f"       giá trị: {vals}")
            print(f"       phiếu ({c.n_votes}): {vt}")

    if args.trace:
        args.trace.write_text(json.dumps({"query": str(args.image), **result.as_dict()},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
