"""Part 4: query-by-example search engine (new fingerprint image -> 5 most similar stored prints).

    query image ──M1-M3 extract──► features (RAM only, never stored)
                                     │
    feature store (MongoDB / JSON) ──┤ global features of all N prints (loaded once)
                                     ▼
      Stage 1 – global set (2.1), all N prints
        orientation field compared almost as seen (±5°, ±4 px)  ─► S_orient
        S_global = S_orient                                      ─► top-30 candidates
        (pattern class, core: computed and reported, weight 0 – see below)
                                     │  local features of the 30 candidates (1 query by id)
                                     ▼
      Stage 2 – local set (2.2), candidates only
        align minutiae (start: best orientation alignment ±30°, ±12 px), pair them,
        S_local = 0.5·S_minu + 0.3·S_rc + 0.2·S_tri
                                     ▼
      Final  S = 0.8·S_global + 0.2·S_local  ─► Top-5 (desc)

How the weights follow from the feature definitions (not from the stored images, so adding images
to the database never requires changing them):
  * Core (2.1b), pattern class (2.1c) and alignment axis (2.1d) are all computed FROM the same 12x12
    orientation field (Poincaré index). Scoring them next to S_orient counts the same information
    twice, plus their rounding errors -> they get weight 0 in the score and are only reported.
    (Check on the 1050 stored prints, leave-one-out: adding them at 0.1/0.1 lowered P@5 of
    "same hand & finger" from 0.484 to 0.469, 95% CI of the change [-0.025, -0.005].)
  * Report 2.3: the local set separates prints whose global structure is nearly identical, so it
    may only re-order near ties -> a small share of the score (0.2).
    (Check: lambda 0..0.25 keeps P@5 within measurement noise, lambda 0.3 lowers it significantly;
    lambda 0.2 raises re-captured-finger rank-1 from 0.47 to 0.72 on 60 simulated re-captures.)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .config import ExtractionConfig
from .matching import (
    OrientationDB,
    class_similarity,
    core_similarity,
    combine_scores,
    fuse_arrays,
    local_score,
    match_local,
    orientation_arrays,
    orientation_search,
    orientation_similarity,
    transform_grid,
)
from .pipeline import extract_features, extract_features_from_array

GLOBAL_FIELDS = ("id", "path", "global_features")


# --------------------------------------------------------------------------------------------
# Feature stores
# --------------------------------------------------------------------------------------------
class FeatureStore(Protocol):
    def load_global(self) -> list[dict[str, Any]]: ...
    def load_local(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]: ...


class MongoFeatureStore:
    """Reads features from the MongoDB collection built by scripts/import_mongodb.py."""

    def __init__(self, uri: str, db: str = "fingerprint_db", collection: str = "fingerprints",
                 timeout_ms: int = 10000) -> None:
        from pymongo import MongoClient

        self._client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)
        self._col = self._client[db][collection]

    def load_global(self) -> list[dict[str, Any]]:
        projection = {"_id": 0, "id": 1, "path": 1, "global_features": 1}
        return list(self._col.find({}, projection).sort("id", 1))

    def load_local(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        cursor = self._col.find({"id": {"$in": list(ids)}}, {"_id": 0, "id": 1, "local_features": 1})
        return {d["id"]: d["local_features"] for d in cursor}

    def count(self) -> int:
        return int(self._col.count_documents({}))

    def close(self) -> None:
        self._client.close()


class JsonFeatureStore:
    """Reads the same documents from output/*.json (offline, no network)."""

    def __init__(self, directory: Path) -> None:
        self._dir = Path(directory)
        files = sorted(self._dir.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"No feature JSON files in {self._dir}")
        self._docs = {}
        for p in files:
            d = json.loads(p.read_text(encoding="utf-8"))
            d.setdefault("id", p.stem)
            self._docs[d["id"]] = d

    def load_global(self) -> list[dict[str, Any]]:
        return [{k: self._docs[i].get(k) for k in GLOBAL_FIELDS} for i in sorted(self._docs)]

    def load_local(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        return {i: self._docs[i]["local_features"] for i in ids if i in self._docs}

    def count(self) -> int:
        return len(self._docs)




# --------------------------------------------------------------------------------------------
# Configuration & results
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SearchConfig:
    top_k: int = 5

    # Stage 1 – global set. Images of the dataset share one frame and the print sits roughly
    # centred and upright (report 1.3), so prints are compared almost as they appear.
    # A wide search (±30°, ±12 px) makes nearly every print look alike (measured: the 200th most
    # similar print still scored 0.93 vs 0.74 without alignment) and hides visible differences.
    shape_rot_range: float = 5.0
    shape_rot_step: float = 5.0
    shape_shift_range: float = 4.0
    shape_shift_step: float = 4.0
    shape_min_overlap: float = 0.5
    orientation_floor: float = 0.5         # mean cos(2·Δθ) mapped to 0 (≈ 30° mean angle gap)
    # S_global = weighted mean of (S_orient, S_class, S_core); undetermined parts are skipped.
    # Class and core are derived from the orientation field itself -> weight 0 (no double counting).
    global_weights: tuple[float, float, float] = (1.0, 0.0, 0.0)
    core_sigma_px: float = 16.0            # 2 blocks: cores 16 px apart -> S_core = 0.61
    n_candidates: int = 30                 # shortlist passed to Stage 2

    # Starting alignment for the minutiae comparison (best orientation agreement, wide grid)
    rot_range: float = 30.0
    rot_step: float = 5.0
    shift_range: float = 12.0
    shift_step: float = 4.0
    min_overlap_ratio: float = 0.35

    # Stage 2 – local set
    refine_rot_window: float = 8.0
    refine_rot_step: float = 2.0
    refine_shift_window: float = 10.0
    vote_bin_px: float = 2.0
    pair_radius_px: float = 6.0
    same_type: bool = True
    local_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)   # (S_minu, S_rc, S_tri)
    # Final S = (1 - local_weight)·S_global + local_weight·S_local. Local details only re-order
    # prints with near-equal global structure (report 2.3) -> small share.
    local_weight: float = 0.2


@dataclass(slots=True)
class Candidate:
    rank: int
    id: str
    path: str
    score: float                           # final S (ranking key, "độ tương đồng")
    s_global: float
    s_orient: float
    s_class: float | None = None
    s_core: float | None = None
    s_local: float | None = None
    s_minu: float | None = None
    s_tri: float | None = None
    s_rc: float | None = None
    n_pairs: int | None = None
    pattern_class: int | None = None
    transform: list[float] | None = None

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for k in ("score", "s_global", "s_orient", "s_class", "s_core", "s_local", "s_minu", "s_tri", "s_rc"):
            if out[k] is not None:
                out[k] = round(float(out[k]), 4)
        return out


@dataclass(slots=True)
class SearchResult:
    results: list[Candidate]
    trace: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"results": [c.as_dict() for c in self.results], "trace": self.trace}


def _opt(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------
class FingerprintSearchEngine:
    def __init__(self, store: FeatureStore, config: SearchConfig | None = None,
                 extraction_config: ExtractionConfig | None = None) -> None:
        self.store = store
        self.config = config or SearchConfig()
        self.extraction_config = extraction_config
        t0 = time.perf_counter()
        self.db = OrientationDB.from_global_docs(store.load_global())
        self.load_seconds = time.perf_counter() - t0
        c = self.config
        self.shape_transforms = transform_grid(c.shape_rot_range, c.shape_rot_step,
                                               c.shape_shift_range, c.shape_shift_step)
        self.transforms = transform_grid(c.rot_range, c.rot_step, c.shift_range, c.shift_step)

    # -- feature extraction for the query (kept in memory only) ----------------------------
    def extract_query(self, image: str | Path | np.ndarray) -> dict[str, Any]:
        if isinstance(image, np.ndarray):
            return extract_features_from_array(image, self.extraction_config).to_dict()
        return extract_features(Path(image), self.extraction_config).to_dict()

    # -- full search --------------------------------------------------------------------------
    def search(self, image: str | Path | np.ndarray, *, with_trace: bool = True) -> SearchResult:
        t0 = time.perf_counter()
        q = self.extract_query(image)
        t1 = time.perf_counter()
        result = self.search_features(q, with_trace=with_trace)
        if with_trace:
            result.trace["timing_ms"]["extract"] = round(1000 * (t1 - t0), 1)
            result.trace["timing_ms"]["total"] = round(1000 * (time.perf_counter() - t0), 1)
        return result

    def global_scores(self, q: dict[str, Any]) -> dict[str, np.ndarray]:
        """Stage 1 for all N stored prints: S_orient, S_class, S_core, S_global + wide alignment."""
        c = self.config
        g = q["global_features"]
        q_theta, q_w = orientation_arrays(g)
        shape = orientation_search(q_theta, q_w, self.db, self.shape_transforms, c.shape_min_overlap)
        wide = orientation_search(q_theta, q_w, self.db, self.transforms, c.min_overlap_ratio)
        s_orient = orientation_similarity(shape.score, c.orientation_floor)
        s_class = class_similarity(g.get("pattern_class"), self.db.pattern_class)
        s_core = core_similarity((g.get("singular_points") or {}).get("core"), self.db.core, c.core_sigma_px)
        s_global = fuse_arrays([s_orient, s_class, s_core], c.global_weights)
        return {"s_orient": s_orient, "s_class": s_class, "s_core": s_core, "s_global": s_global,
                "wide_score": wide.score, "wide_transform": wide.transform_index}

    def score_candidates(self, q: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Stage 1 + Stage 2 for one query; returns per-candidate component scores (unsorted)."""
        c = self.config
        timing: dict[str, float] = {}

        t = time.perf_counter()
        gs = self.global_scores(q)
        cand_idx = [int(i) for i in np.argsort(-gs["s_global"], kind="stable")[: c.n_candidates]]
        timing["stage1"] = round(1000 * (time.perf_counter() - t), 1)

        t = time.perf_counter()
        local = self.store.load_local([self.db.ids[i] for i in cand_idx])
        timing["load_local"] = round(1000 * (time.perf_counter() - t), 1)

        t = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for i in cand_idx:
            tr0 = self.transforms[int(gs["wide_transform"][i])]
            row = {
                "index": i,
                "id": self.db.ids[i],
                "path": self.db.paths[i],
                "pattern_class": None if self.db.pattern_class[i] < 0 else int(self.db.pattern_class[i]),
                "s_global": float(gs["s_global"][i]),
                "s_orient": float(gs["s_orient"][i]),
                "s_class": _opt(gs["s_class"][i]),
                "s_core": _opt(gs["s_core"][i]),
                "coarse_transform": tr0.as_list(),
            }
            d_local = local.get(self.db.ids[i])
            if d_local is not None:
                m = match_local(
                    q["local_features"], d_local, tr0,
                    rot_window=c.refine_rot_window, rot_step=c.refine_rot_step,
                    shift_window=c.refine_shift_window, bin_px=c.vote_bin_px,
                    pair_radius=c.pair_radius_px, same_type=c.same_type,
                )
                row.update(s_minu=m.s_minu, s_tri=m.s_tri, s_rc=m.s_rc, n_pairs=m.n_pairs,
                           n_stored=m.n_stored, transform=m.transform.as_list(), pairs=m.pairs,
                           s_local=local_score(m, c.local_weights))
            row["score"] = combine_scores(row["s_global"], row.get("s_local"), c.local_weight)
            rows.append(row)
        timing["stage2"] = round(1000 * (time.perf_counter() - t), 1)
        return rows, {"timing_ms": timing, "shape_order": cand_idx[:10], "globals": gs}

    @staticmethod
    def rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda r: (-r["score"], -r["s_global"], r["id"]))

    def search_features(self, q: dict[str, Any], *, with_trace: bool = True) -> SearchResult:
        rows, info = self.score_candidates(q)
        ranked = self.rank(rows)
        top = [
            Candidate(rank=k + 1, id=r["id"], path=r["path"], score=r["score"], s_global=r["s_global"],
                      s_orient=r["s_orient"], s_class=r["s_class"], s_core=r["s_core"],
                      s_local=r.get("s_local"), s_minu=r.get("s_minu"),
                      s_tri=r.get("s_tri"), s_rc=r.get("s_rc"), n_pairs=r.get("n_pairs"),
                      pattern_class=r["pattern_class"], transform=r.get("transform"))
            for k, r in enumerate(ranked[: self.config.top_k])
        ]
        trace: dict[str, Any] = {}
        if with_trace:
            gq, lq = q["global_features"], q["local_features"]
            gs = info["globals"]
            trace = {
                "query_features": {
                    "pattern_class": gq.get("pattern_class"),
                    "core": gq["singular_points"]["core"],
                    "delta": gq["singular_points"]["delta"],
                    "alignment_axis": gq.get("alignment_axis"),
                    "valid_blocks": int(np.sum(gq.get("orientation_valid", []))),
                    "n_minutiae": len(lq["minutiae"]),
                    "n_triangles": len(lq["triangles"]),
                    "n_ridge_counts": len(lq["ridge_counts"]),
                },
                "stage1_shape_top10": [
                    {"rank": k + 1, "id": self.db.ids[i], "s_global": round(float(gs["s_global"][i]), 4),
                     "s_orient": round(float(gs["s_orient"][i]), 4)}
                    for k, i in enumerate(info["shape_order"])
                ],
                "top_pairs": [
                    {"id": r["id"], "pairs": [[qi, di] for qi, di in sorted(r.get("pairs", {}).items())]}
                    for r in ranked[: self.config.top_k]
                ],
                "global_weights": list(self.config.global_weights),
                "local_weights": list(self.config.local_weights),
                "local_weight": self.config.local_weight,
                "n_stored": len(self.db),
                "n_candidates": len(rows),
                "timing_ms": info["timing_ms"],
            }
        return SearchResult(results=top, trace=trace)
