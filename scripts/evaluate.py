"""Đánh giá hệ thống tìm kiếm (Phần 4c): chạy lại được, in bảng và ghi JSON.

    python scripts/evaluate.py          # đọc output/*.json + output/clustering/, ảnh ở ../../Fingerprint_Req1_RoNet

Các cách được đo trên cùng dữ liệu:
    "2 tầng, theo cụm" : cách của hệ thống (tầng 1 cosine trường hướng trong 3 cụm -> 30 ứng viên,
                         tầng 2 bỏ phiếu: trường hướng, minutiae, số vân, tam giác);
    "2 tầng, toàn bộ"  : như trên nhưng tầng 1 so với mọi ảnh (để đo ảnh hưởng của việc tìm theo cụm);
    "chỉ tầng 1"       : chỉ cosine trường hướng (để thấy tầng 2 thay đổi kết quả thế nào).
Các phép đo:
  1. Tự tìm lại: mỗi ảnh trong CSDL làm truy vấn -> chính nó có đứng hạng 1 không.
  2. Kiểu vân của kết quả: trong 4 ảnh còn lại của top 5, tỉ lệ có cùng kiểu vân với ảnh truy vấn
     (kiểu vân không dùng khi xếp hạng); so với chọn ngẫu nhiên.
  3. Ảnh bị biến đổi nhẹ: xoay, dịch, thêm nhiễu một ảnh CSDL rồi trích lại đặc trưng -> ảnh gốc có nằm
     trong 5 kết quả không, đứng hạng 1 không. Hai nhóm: xoay ≤ 5° và xoay 6–15°.
  4. Tìm theo cụm: tỉ lệ CSDL phải so ở tầng 1, tỉ lệ top 5 trùng với so toàn bộ, thời gian.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from fingerprint_extractor.search import FingerprintSearchEngine, JsonFeatureStore, SearchConfig  # noqa: E402


def _perturb(gray: np.ndarray, rot: float, tx: float, ty: float, rng: np.random.Generator) -> np.ndarray:
    import cv2

    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(gray.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    out = out * rng.uniform(0.9, 1.1) + rng.normal(0, 8, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Đánh giá hệ thống tìm kiếm vân tay.")
    p.add_argument("--features", type=Path, default=ROOT_DIR / "output")
    p.add_argument("--images", type=Path, default=ROOT_DIR.parent.parent / "Fingerprint_Req1_RoNet")
    p.add_argument("--n-perturbed", type=int, default=40, help="Số ảnh biến đổi cho mỗi nhóm góc xoay")
    p.add_argument("--n-probe", type=int, default=SearchConfig().n_probe)
    p.add_argument("--out", type=Path, default=ROOT_DIR / "output" / "evaluation" / "evaluation.json")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)

    store = JsonFeatureStore(args.features)
    configs = {
        "2 tầng, theo cụm": SearchConfig(n_probe=args.n_probe),
        "2 tầng, toàn bộ": SearchConfig(use_clusters=False),
        "chỉ tầng 1": SearchConfig(fusion="cosine", n_probe=args.n_probe),
    }
    engines = {name: FingerprintSearchEngine(store, cfg) for name, cfg in configs.items()}
    main_eng = engines["2 tầng, theo cụm"]
    ids = main_eng.ids
    n = len(ids)
    docs = {i: json.loads((args.features / f"{i}.json").read_text(encoding="utf-8")) for i in ids}
    pclass = {i: docs[i]["global_features"].get("pattern_class") for i in ids}
    pc_rand = sum(sum(pclass[j] == pclass[i] for j in ids if j != i) for i in ids) / (n * (n - 1))
    result: dict = {"n_images": n, "same_pattern_class_random": pc_rand, "methods": {}}
    tops: dict[str, dict[str, list[str]]] = {}

    # ---- 1, 2, 4: every stored print as a query ----------------------------------------------------
    for name, eng in engines.items():
        t0 = time.perf_counter()
        self_rank1, same_pc, searched, tops[name] = 0, [], [], {}
        for i in ids:
            res = eng.search_features(docs[i], with_trace=False)
            top = [c.id for c in res.results]
            tops[name][i] = top
            self_rank1 += int(top[0] == i)
            others = [j for j in top if j != i][:4]
            same_pc.append(np.mean([pclass[j] == pclass[i] for j in others]))
            searched.append(res.clusters["n_searched"] / n if res.clusters else 1.0)
        result["methods"][name] = {
            "self_rank1": self_rank1 / n,
            "same_pattern_class_top4": float(np.mean(same_pc)),
            "searched_fraction": float(np.mean(searched)),
            "search_ms_per_query": 1000 * (time.perf_counter() - t0) / n,
        }
        print(f"  xong: {name}", flush=True)
    full = tops["2 tầng, toàn bộ"]
    r = result["methods"]["2 tầng, theo cụm"]
    r["same_top5_as_full"] = float(np.mean([len(set(tops["2 tầng, theo cụm"][i]) & set(full[i])) / 5 for i in ids]))
    if main_eng.cluster_model is not None:
        r["k"], r["n_probe"] = main_eng.cluster_model.k, args.n_probe
    r["changed_by_tier2"] = float(np.mean([len(set(tops["2 tầng, theo cụm"][i]) - set(tops["chỉ tầng 1"][i])) / 5
                                           for i in ids]))

    # ---- 3: slightly transformed copies of stored prints (features extracted once, searched by each method) --
    if args.images.is_dir():
        from PIL import Image

        rng = np.random.default_rng(args.seed)
        picked = rng.choice(ids, size=2 * args.n_perturbed, replace=False)
        ranks = {name: {"xoay ≤ 5°": [], "xoay 6–15°": []} for name in engines}
        t_ext = []
        for k, i in enumerate(picked):
            small = k < args.n_perturbed
            rot = rng.uniform(-5, 5) if small else rng.choice([-1, 1]) * rng.uniform(6, 15)
            tx, ty = rng.uniform(-4, 4, 2)
            img = _perturb(np.asarray(Image.open(args.images / f"{i}.BMP").convert("L")), rot, tx, ty, rng)
            t = time.perf_counter()
            q = main_eng.extract_query(img)
            t_ext.append(time.perf_counter() - t)
            for name, eng in engines.items():
                top = [c.id for c in eng.search_features(q, with_trace=False).results]
                ranks[name]["xoay ≤ 5°" if small else "xoay 6–15°"].append(top.index(i) + 1 if i in top else 99)
        for name in engines:
            result["methods"][name]["perturbed"] = {
                g: {"n": len(rr), "rank1": float(np.mean(np.array(rr) == 1)), "top5": float(np.mean(np.array(rr) <= 5))}
                for g, rr in ranks[name].items()}
        result["extract_ms_per_image"] = 1000 * float(np.mean(t_ext))
    else:
        print(f"(Bỏ qua mục 3: không thấy thư mục ảnh {args.images})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Số ảnh trong CSDL: {n}; thời gian trích đặc trưng {result.get('extract_ms_per_image', float('nan')):.0f} ms/ảnh")
    for name, r in result["methods"].items():
        head = f"[{name}]" + (f" k={r['k']}, dò {r['n_probe']} cụm" if "k" in r else "")
        print(head)
        print(f"  tầng 1 so với {100 * r['searched_fraction']:.1f}% CSDL, tìm kiếm {r['search_ms_per_query']:.0f} ms/truy vấn")
        if "same_top5_as_full" in r:
            print(f"  top 5 trùng với so toàn bộ: {100 * r['same_top5_as_full']:.1f}%; "
                  f"tầng 2 thay {100 * r['changed_by_tier2']:.1f}% ảnh của top 5 so với chỉ tầng 1")
        print(f"  ảnh có sẵn tự đứng hạng 1: {100 * r['self_rank1']:.1f}%")
        print(f"  4 ảnh còn lại cùng kiểu vân với ảnh truy vấn: {100 * r['same_pattern_class_top4']:.1f}% "
              f"(ngẫu nhiên {100 * pc_rand:.1f}%)")
        for g, rr in r.get("perturbed", {}).items():
            print(f"  ảnh CSDL bị biến đổi, {g} ({rr['n']} ảnh): ảnh gốc hạng 1 {100 * rr['rank1']:.0f}%, "
                  f"trong top 5 {100 * rr['top5']:.0f}%")
    print(f"Đã ghi {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
