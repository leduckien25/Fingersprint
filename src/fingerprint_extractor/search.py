"""Part 4: query-by-example search engine (new fingerprint image -> 5 most similar stored prints).

Two tiers, "from global to local" (report section 2.3), on top of the vector database + cluster index
of Lecture 7 (Vector database and Clustering):

    Offline (scripts/cluster_dataset.py)
        every stored print -> orientation vector v (288 values, |v| = 1); K-Means (k = 8)
        -> cluster_id (indexed by idx_cluster_id) + centroids (cluster_meta)

    Query (this module)
        1. extract the features of the query image (kept in RAM, never stored)
        2. v_q = orientation_vector(query)
        3. d_k = |v_q - c_k| to the 8 centroids -> select the 3 nearest clusters (multi-probe)
        4. Tier 1 (global): query ONLY prints in those 3 clusters from MongoDB using idx_cluster_id
           ({"cluster_id": {"$in": probed}}), then compute sim(q, d) = cosine(v_q, v_d)
        5. keep the N = 30 prints with the highest sim as candidates
        6. Tier 2 (local, matching.py): query local_features of only those 30 candidates
           ({"id": {"$in": cand_ids}}), compute S_minu, S_rc, S_tri and combine by rank_fusion -> Top 5.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .clustering import ClusterModel, orientation_vector
from .config import ExtractionConfig
from .matching import (
    OrientationDB,
    Transform,
    match_local,
    orientation_arrays,
    orientation_search,
    rank_fusion,
    transform_grid,
    triangle_shape_score,
)
from .pipeline import extract_features, extract_features_from_array

GLOBAL_FIELDS = ("id", "path", "global_features", "cluster_id")
CLUSTER_META_ID = "kmeans_model"
VECTOR_DIM = 288


# --------------------------------------------------------------------------------------------
# Feature stores
# --------------------------------------------------------------------------------------------
class FeatureStore(Protocol):
    def load_global(self) -> list[dict[str, Any]]: ...
    def load_cluster_model(self) -> dict[str, Any] | None: ...
    def load_local(self, ids: list[str]) -> dict[str, dict[str, Any]]: ...


class MongoFeatureStore:
    """Reads features directly from MongoDB using idx_cluster_id (Tier 1) and idx_id_unique (Tier 2)."""

    def __init__(
        self,
        uri: str,
        db: str = "fingerprint_db",
        collection: str = "fingerprints",
        timeout_ms: int = 10000,
        *,
        tls_ca_file: str | None = None,
        tls_allow_invalid_certificates: bool = False,
        client_factory: Any = None,
    ) -> None:
        from pymongo import MongoClient

        factory = client_factory or MongoClient
        kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": timeout_ms}
        if tls_allow_invalid_certificates:
            kwargs["tlsAllowInvalidCertificates"] = True

        resolved_ca = tls_ca_file
        if resolved_ca is None and factory is MongoClient:
            try:
                import certifi  # type: ignore[import-not-found]

                resolved_ca = certifi.where()
            except ImportError:
                resolved_ca = None
        if resolved_ca:
            kwargs["tlsCAFile"] = resolved_ca

        self._client = factory(uri, **kwargs)
        self._col = self._client[db][collection]
        self._meta = self._client[db]["cluster_meta"]

    def __enter__(self) -> "MongoFeatureStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def load_cluster_model(self) -> dict[str, Any] | None:
        """K-Means model written by scripts/cluster_dataset.py --save-to-mongodb (cluster_meta)."""
        return self._meta.find_one({"_id": CLUSTER_META_ID}, {"_id": 0})

    def cluster_summary(self, k: int) -> tuple[list[int], int, bool]:
        """Count prints per cluster via MongoDB aggregation without transferring feature payloads."""
        sizes = [0] * k
        total = 0
        all_clustered = True
        for row in self._col.aggregate([{"$group": {"_id": "$cluster_id", "count": {"$sum": 1}}}]):
            cnt = int(row.get("count", 0))
            total += cnt
            cid = row.get("_id")
            if type(cid) is int and 0 <= cid < k:
                sizes[cid] += cnt
            else:
                all_clustered = False
        return sizes, total, all_clustered and total > 0

    def load_global_by_clusters(self, cluster_ids: Sequence[int]) -> list[dict[str, Any]]:
        """Query only global_features of prints in `cluster_ids` using MongoDB index idx_cluster_id."""
        cids = [int(c) for c in cluster_ids]
        if not cids:
            return []
        projection = {"_id": 0, "id": 1, "path": 1, "global_features": 1, "cluster_id": 1}
        return list(self._col.find({"cluster_id": {"$in": cids}}, projection).sort("id", 1))

    def load_ids(self) -> list[str]:
        """Return sorted document IDs (id-only projection)."""
        return [str(d["id"]) for d in self._col.find({}, {"_id": 0, "id": 1}).sort("id", 1)]

    def load_global(self) -> list[dict[str, Any]]:
        """Fallback scan of all documents when clustering is disabled or incomplete."""
        projection = {"_id": 0, "id": 1, "path": 1, "global_features": 1, "cluster_id": 1}
        return list(self._col.find({}, projection).sort("id", 1))

    def load_local(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """local_features of the Stage-2 candidates only (one query, uses unique index idx_id_unique)."""
        id_list = list(ids)
        if not id_list:
            return {}
        cur = self._col.find({"id": {"$in": id_list}}, {"_id": 0, "id": 1, "local_features": 1})
        return {d["id"]: d.get("local_features") or {} for d in cur}

    def count(self) -> int:
        return int(self._col.count_documents({}))

    def close(self) -> None:
        self._client.close()


class JsonFeatureStore:
    """Reads the same documents from output/*.json (offline, no network)."""

    def __init__(self, directory: Path, cluster_dir: Path | None = None) -> None:
        self._dir = Path(directory)
        files = sorted(self._dir.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"No feature JSON files in {self._dir}")
        self._docs: dict[str, dict[str, Any]] = {}
        for p in files:
            d = json.loads(p.read_text(encoding="utf-8"))
            d.setdefault("id", p.stem)
            self._docs[d["id"]] = d
        # clustering written by scripts/cluster_dataset.py (output/clustering/*.json)
        self._cluster_dir = Path(cluster_dir) if cluster_dir else self._dir / "clustering"
        assignments = self._cluster_dir / "cluster_assignments.json"
        if assignments.is_file():
            for a in json.loads(assignments.read_text(encoding="utf-8")):
                if a.get("id") in self._docs:
                    self._docs[a["id"]]["cluster_id"] = int(a["cluster_id"])
        self._sorted_ids = sorted(self._docs)

    def load_ids(self) -> list[str]:
        return list(self._sorted_ids)

    def cluster_summary(self, k: int) -> tuple[list[int], int, bool]:
        sizes = [0] * k
        total = len(self._sorted_ids)
        all_clustered = total > 0
        for doc_id in self._sorted_ids:
            cid = self._docs[doc_id].get("cluster_id")
            if type(cid) is int and 0 <= cid < k:
                sizes[cid] += 1
            else:
                all_clustered = False
        return sizes, total, all_clustered

    def load_global_by_clusters(self, cluster_ids: Sequence[int]) -> list[dict[str, Any]]:
        wanted = {int(c) for c in cluster_ids}
        if not wanted:
            return []
        return [
            {k: self._docs[doc_id].get(k) for k in GLOBAL_FIELDS}
            for doc_id in self._sorted_ids
            if self._docs[doc_id].get("cluster_id") in wanted
        ]

    def load_global(self) -> list[dict[str, Any]]:
        return [{k: self._docs[i].get(k) for k in GLOBAL_FIELDS} for i in self._sorted_ids]

    def load_cluster_model(self) -> dict[str, Any] | None:
        path = self._cluster_dir / "cluster_model.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def load_local(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        return {i: self._docs[i].get("local_features") or {} for i in ids if i in self._docs}

    def count(self) -> int:
        return len(self._docs)


# --------------------------------------------------------------------------------------------
# Configuration & results
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SearchConfig:
    top_k: int = 5
    # Cluster-based query (Lecture 7): probe the n_probe clusters nearest to the query ("multi-probe:
    # search 2–3 nearest clusters to avoid missing border points"). use_clusters=False compares with
    # every stored print.
    use_clusters: bool = True
    n_probe: int = 3
    # How the prints are ranked:
    #   "tiered"  Tier 1 (global): cosine of the orientation vectors on the probed prints -> n_candidates;
    #             Tier 2 (local): orientation, minutiae, ridge count and triangles each vote on the
    #             candidates, final score = mean vote (default)
    #   "cosine"  Tier 1 only: top 5 by the orientation cosine
    fusion: str = "tiered"
    n_candidates: int = 30
    # search range of the start alignment for the minutiae comparison (degrees, pixels)
    align_rotation: float = 30.0
    align_rotation_step: float = 5.0
    align_shift: float = 12.0
    align_shift_step: float = 4.0


# features that vote in Tier 2; pattern class, core, delta and alignment axis are only shown
# (they are computed from the orientation field, which already votes, and are often undetermined)
VOTING_FEATURES = ("orientation", "minutiae", "ridge_count", "triangles")
SHOWN_FEATURES = ("pattern_class", "core", "delta", "alignment_axis")


@dataclass(slots=True)
class Candidate:
    rank: int
    id: str
    path: str
    score: float  # final similarity in [0, 1]: mean of the votes (cosine sim for fusion "cosine")
    cluster_id: int | None = None
    sim: float | None = None  # Tier 1: cosine of the orientation vectors
    tier1_rank: int | None = None  # rank by sim among the probed prints
    # comparison value per feature (None = undetermined for this pair):
    # orientation = sim, pattern_class = 1 same / 0 different, core / delta = distance in px,
    # alignment_axis = angle difference in degrees, minutiae = S_minu, ridge_count = S_rc, triangles = S_tri
    values: dict[str, float | None] = field(default_factory=dict)
    votes: dict[str, float | None] = field(default_factory=dict)  # vote in [0, 1] of each feature used
    n_votes: int = 0
    n_pairs: int | None = None  # paired minutiae

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for k in ("score", "sim"):
            if out[k] is not None:
                out[k] = round(float(out[k]), 4)
        for k in ("values", "votes"):
            out[k] = {f: None if v is None else round(float(v), 4) for f, v in out[k].items()}
        return out


@dataclass(slots=True)
class SearchResult:
    results: list[Candidate]
    clusters: dict[str, Any] | None = None  # which clusters were searched (None = whole database)
    trace: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"results": [c.as_dict() for c in self.results], "clusters": self.clusters, "trace": self.trace}


def _point(p: Any) -> list[float]:
    return [float(p[0]), float(p[1])] if p is not None else [np.nan, np.nan]


def _num(x: Any) -> float:
    return np.nan if x is None else float(x)


def _nan_to_none(x: float) -> float | None:
    return None if not np.isfinite(x) else float(x)


def _orientation_vectors_batch(docs: Sequence[dict[str, Any]]) -> np.ndarray:
    """Vectorised 288-d L2-normalised orientation vectors for a sequence of feature documents."""
    n = len(docs)
    if n == 0:
        return np.empty((0, VECTOR_DIM), dtype=np.float64)
    try:
        angles = np.asarray([d["global_features"]["orientation_field"] for d in docs], dtype=np.float64)
        if angles.shape != (n, 12, 12):
            raise ValueError("Non-canonical orientation shape")
        rels_raw = [d["global_features"].get("orientation_reliability") for d in docs]
        if any(r is None for r in rels_raw):
            rels = np.stack(
                [
                    np.ones((12, 12), dtype=np.float64)
                    if r is None or np.asarray(r).shape != (12, 12)
                    else np.asarray(r, dtype=np.float64)
                    for r in rels_raw
                ],
                axis=0,
            )
        else:
            rels = np.asarray(rels_raw, dtype=np.float64)
            if rels.shape != (n, 12, 12):
                raise ValueError("Non-canonical reliability shape")
        theta2 = 2.0 * np.radians(angles)
        vecs = np.concatenate(
            [(rels * np.cos(theta2)).reshape(n, 144), (rels * np.sin(theta2)).reshape(n, 144)],
            axis=1,
        )
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.divide(vecs, norms, out=np.zeros_like(vecs, dtype=np.float64), where=norms > 1e-9)
    except (KeyError, TypeError, ValueError):
        return np.vstack([orientation_vector(d) for d in docs])


def _extract_global_arrays(
    docs: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = [str(d["id"]) for d in docs]
    paths = [str(d.get("path") or f"{d['id']}.BMP") for d in docs]
    cluster_id = np.array([-1 if d.get("cluster_id") is None else int(d["cluster_id"]) for d in docs], dtype=np.int64)
    gfs = [d["global_features"] for d in docs]
    pattern_class = np.array([_num(g.get("pattern_class")) for g in gfs], dtype=np.float64)
    core = np.array([_point((g.get("singular_points") or {}).get("core")) for g in gfs], dtype=np.float64).reshape(-1, 2)
    delta = np.array(
        [_point((g.get("singular_points") or {}).get("delta")) for g in gfs], dtype=np.float64
    ).reshape(-1, 2)
    axis = np.array([_num(g.get("alignment_axis")) for g in gfs], dtype=np.float64)
    return ids, paths, cluster_id, pattern_class, core, delta, axis


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------
class FingerprintSearchEngine:
    def __init__(
        self,
        store: FeatureStore,
        config: SearchConfig | None = None,
        extraction_config: ExtractionConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or SearchConfig()
        self.extraction_config = extraction_config
        t0 = time.perf_counter()

        c = self.config
        self.transforms = transform_grid(c.align_rotation, c.align_rotation_step, c.align_shift, c.align_shift_step)
        self._ids: list[str] | None = None
        self.direct_cluster_query = False

        # Validate stored clustering model first so MongoFeatureStore avoids full collection load.
        model, note = self._load_valid_cluster_model()
        supports_direct = hasattr(store, "cluster_summary") and hasattr(store, "load_global_by_clusters")

        if self.config.use_clusters and model is not None and supports_direct:
            sizes, total, all_clustered = store.cluster_summary(model.k)  # type: ignore[attr-defined]
            if all_clustered:
                self.cluster_model: ClusterModel | None = model
                self.cluster_sizes = sizes
                self.n_total = total
                n_probe_eff = max(1, min(c.n_probe, model.k))
                self.cluster_note = f"K-Means k={model.k}, dò {n_probe_eff} cụm gần nhất trực tiếp trên DB"
                self.direct_cluster_query = True
                self._full_docs: list[dict[str, Any]] = []
                self._full_vectors = np.empty((0, VECTOR_DIM), dtype=np.float64)
                self._full_cluster_id = np.empty(0, dtype=np.int64)
                self._full_pattern_class = np.empty(0, dtype=np.float64)
                self._full_core = np.empty((0, 2), dtype=np.float64)
                self._full_delta = np.empty((0, 2), dtype=np.float64)
                self._full_axis = np.empty(0, dtype=np.float64)
                self._full_paths: list[str] = []
                self.load_seconds = time.perf_counter() - t0
                return
            note = "có ảnh chưa được gán cụm -> so với toàn bộ CSDL"

        # Fallback path: load all global_features (e.g., use_clusters=False, missing/mixed model, unclustered prints)
        docs = store.load_global()
        self._full_docs = docs
        (
            ids,
            self._full_paths,
            self._full_cluster_id,
            self._full_pattern_class,
            self._full_core,
            self._full_delta,
            self._full_axis,
        ) = _extract_global_arrays(docs)
        self._ids = ids
        self.n_total = len(docs)
        self._full_vectors = _orientation_vectors_batch(docs)

        if not self.config.use_clusters:
            self.cluster_model = None
            self.cluster_sizes = []
            self.cluster_note = "tắt tìm theo cụm -> so với toàn bộ CSDL"
        elif model is None:
            self.cluster_model = None
            self.cluster_sizes = []
            self.cluster_note = note
        elif len(self._full_cluster_id) == 0 or self._full_cluster_id.min() < 0 or self._full_cluster_id.max() >= model.k:
            self.cluster_model = None
            self.cluster_sizes = []
            self.cluster_note = "có ảnh chưa được gán cụm -> so với toàn bộ CSDL"
        else:
            self.cluster_model = model
            self.cluster_sizes = np.bincount(self._full_cluster_id, minlength=model.k).tolist()
            n_probe_eff = max(1, min(c.n_probe, model.k))
            self.cluster_note = f"K-Means k={model.k}, dò {n_probe_eff} cụm gần nhất"
        self.load_seconds = time.perf_counter() - t0

    @property
    def ids(self) -> list[str]:
        if self._ids is None:
            loader = getattr(self.store, "load_ids", None)
            if loader is not None:
                self._ids = loader()
            else:
                self._ids = [str(d["id"]) for d in self.store.load_global()]
        return self._ids

    def __len__(self) -> int:
        return self.n_total

    # -- clusters --------------------------------------------------------------------------------
    def _load_valid_cluster_model(self) -> tuple[ClusterModel | None, str]:
        """Validate stored K-Means model: must use orientation vectors and valid (k, 288) centroids."""
        loader = getattr(self.store, "load_cluster_model", None)
        raw = loader() if loader else None
        if not raw:
            return None, "chưa có mô hình phân cụm -> so với toàn bộ CSDL"
        model = ClusterModel.from_dict(raw)
        if model.method != "orientation":
            return None, f"mô hình phân cụm '{model.method}' không dùng để tìm kiếm -> so với toàn bộ CSDL"
        centroids = np.asarray(model.centroids, dtype=np.float64)
        if model.k < 1 or centroids.shape != (model.k, VECTOR_DIM):
            return None, "mô hình phân cụm sai kích thước tâm cụm -> so với toàn bộ CSDL"
        return model, ""

    def select_probed_clusters(self, v_q: np.ndarray) -> tuple[list[int], dict[str, Any] | None]:
        """Select the n_probe nearest cluster IDs to query vector v_q."""
        if self.cluster_model is None or not self.config.use_clusters:
            return [], None
        m = self.cluster_model
        centroids = np.asarray(m.centroids, dtype=np.float64)
        dist = np.linalg.norm(centroids - v_q[None, :], axis=1)  # d_k = |v_q - c_k|
        order = np.argsort(dist, kind="stable")
        n_probe = max(1, min(self.config.n_probe, m.k))
        probed = [int(k) for k in order[:n_probe]]
        info = {
            "k": m.k,
            "probed": probed,
            "distances": [[int(k), round(float(dist[k]), 4)] for k in order],
            "sizes": list(self.cluster_sizes),
            "n_searched": 0,
            "n_total": self.n_total,
        }
        return probed, info

    # -- query -----------------------------------------------------------------------------------
    def extract_query(self, image: str | Path | np.ndarray) -> dict[str, Any]:
        """Step 1: features of the query image (kept in memory only)."""
        if isinstance(image, np.ndarray):
            return extract_features_from_array(image, self.extraction_config).to_dict()
        return extract_features(Path(image), self.extraction_config).to_dict()

    def search(self, image: str | Path | np.ndarray, *, with_trace: bool = True) -> SearchResult:
        t0 = time.perf_counter()
        q = self.extract_query(image)
        t1 = time.perf_counter()
        result = self.search_features(q, with_trace=with_trace)
        if with_trace:
            result.trace["timing_ms"]["extract"] = round(1000 * (t1 - t0), 1)
            result.trace["timing_ms"]["total"] = round(1000 * (time.perf_counter() - t0), 1)
        return result

    @staticmethod
    def _global_values_for(
        q: dict[str, Any],
        sim: np.ndarray,
        pattern_class: np.ndarray,
        core: np.ndarray,
        delta: np.ndarray,
        axis: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Comparison value of every global feature (NaN = undetermined)."""
        g = q["global_features"]
        sp = g.get("singular_points") or {}
        qc, qd = _point(sp.get("core")), _point(sp.get("delta"))
        q_cls, q_axis = _num(g.get("pattern_class")), _num(g.get("alignment_axis"))
        same = np.where(np.isfinite(pattern_class) & np.isfinite(q_cls), (pattern_class == q_cls).astype(np.float64), np.nan)
        diff = np.abs(axis - q_axis) % 180.0
        return {
            "orientation": sim,
            "pattern_class": same,
            "core": np.hypot(core[:, 0] - qc[0], core[:, 1] - qc[1]),
            "delta": np.hypot(delta[:, 0] - qd[0], delta[:, 1] - qd[1]),
            "alignment_axis": np.minimum(diff, 180.0 - diff),
        }

    def search_features(self, q: dict[str, Any], *, with_trace: bool = True) -> SearchResult:
        cfg = self.config
        t0 = time.perf_counter()
        v_q = orientation_vector(q)  # step 2
        t1 = time.perf_counter()
        probed, cluster_info = self.select_probed_clusters(v_q)  # step 3
        t2 = time.perf_counter()

        if self.direct_cluster_query and cluster_info is not None:
            # Query ONLY the prints belonging to the probed clusters directly via idx_cluster_id.
            docs = self.store.load_global_by_clusters(probed)  # type: ignore[attr-defined]
            cluster_info["n_searched"] = len(docs)
            ids, paths, cids, pcls, core, delta, axis = _extract_global_arrays(docs)
            vectors = _orientation_vectors_batch(docs)
        elif cluster_info is not None:
            rows = np.flatnonzero(np.isin(self._full_cluster_id, probed))
            cluster_info["n_searched"] = int(len(rows))
            docs = [self._full_docs[int(r)] for r in rows]
            ids = [self.ids[int(r)] for r in rows]
            paths = [self._full_paths[int(r)] for r in rows]
            cids = self._full_cluster_id[rows]
            pcls = self._full_pattern_class[rows]
            core = self._full_core[rows]
            delta = self._full_delta[rows]
            axis = self._full_axis[rows]
            vectors = self._full_vectors[rows]
        else:
            docs = self._full_docs
            ids = self.ids
            paths = self._full_paths
            cids = self._full_cluster_id
            pcls = self._full_pattern_class
            core = self._full_core
            delta = self._full_delta
            axis = self._full_axis
            vectors = self._full_vectors

        sim = vectors @ v_q if len(docs) > 0 else np.empty(0, dtype=np.float64)  # step 4: cosine (unit vectors)
        order = np.argsort(-sim, kind="stable")  # Tier 1 ranking
        g_values = self._global_values_for(q, sim, pcls, core, delta, axis)
        t3 = time.perf_counter()

        trace: dict[str, Any] = {}
        if cfg.fusion == "cosine":
            top = [
                Candidate(
                    rank=k + 1,
                    id=ids[int(j)],
                    path=paths[int(j)],
                    score=float(sim[int(j)]),
                    cluster_id=None if cids[int(j)] < 0 else int(cids[int(j)]),
                    sim=float(sim[int(j)]),
                    tier1_rank=k + 1,
                    values={f: _nan_to_none(v[int(j)]) for f, v in g_values.items()},
                )
                for k, j in enumerate(order[: cfg.top_k])
            ]
        else:
            cand = order[: cfg.n_candidates]  # step 5: N candidates
            cand_docs = [docs[int(j)] for j in cand]
            cand_ids = [ids[int(j)] for j in cand]
            cand_paths = [paths[int(j)] for j in cand]
            cand_cids = cids[cand] if len(cand) > 0 else np.empty(0, dtype=np.int64)
            cand_sim = sim[cand] if len(cand) > 0 else np.empty(0, dtype=np.float64)
            cand_g = {f: v[cand] for f, v in g_values.items()}
            top, trace = self._tier2(q, cand_docs, cand_ids, cand_paths, cand_cids, cand_sim, cand_g)
        t4 = time.perf_counter()

        if not with_trace:
            return SearchResult(results=top, clusters=cluster_info, trace={})

        rel_q = q["global_features"].get("orientation_reliability")
        n_blocks_used = int(np.sum(np.asarray(rel_q, dtype=np.float64) > 0)) if rel_q is not None else 144
        trace.update(
            {
                "fusion": cfg.fusion,
                "query_vector_norm_before": float(np.linalg.norm(_raw_orientation_vector(q))),
                "n_blocks_used": n_blocks_used,
                "n_minutiae": len((q.get("local_features") or {}).get("minutiae", [])),
                "tier1": [
                    {
                        "rank": k + 1,
                        "id": ids[int(j)],
                        "sim": round(float(sim[int(j)]), 4),
                        "cluster_id": int(cids[int(j)]),
                    }
                    for k, j in enumerate(order[: cfg.n_candidates])
                ],
                "clusters": cluster_info or self.cluster_note,
                "n_stored": self.n_total,
                "timing_ms": {
                    "vector": round(1000 * (t1 - t0), 2),
                    "probe": round(1000 * (t2 - t1), 2),
                    "tier1": round(1000 * (t3 - t2), 2),
                    "tier2": round(1000 * (t4 - t3), 2),
                },
            }
        )
        return SearchResult(results=top, clusters=cluster_info, trace=trace)

    def _tier2(
        self,
        q: dict[str, Any],
        cand_docs: list[dict[str, Any]],
        cand_ids: list[str],
        cand_paths: list[str],
        cand_cids: np.ndarray,
        cand_sim: np.ndarray,
        g_values: dict[str, np.ndarray],
    ) -> tuple[list[Candidate], dict[str, Any]]:
        """Tier 2: compare the query with the N candidates on local features, then every feature votes."""
        cfg = self.config
        if not cand_docs:
            return [], {"tier2": []}
        local = self.store.load_local(cand_ids)  # one query: id $in [...]
        q_local = q.get("local_features") or {}
        q_theta, q_w = orientation_arrays(q["global_features"])
        orient_db = OrientationDB.from_global_docs(cand_docs)
        orient = orientation_search(q_theta, q_w, orient_db, self.transforms)
        s_minu, s_rc, s_tri, n_pairs, align = [], [], [], [], []
        for j, doc_id in enumerate(cand_ids):
            d_local = local.get(doc_id, {})
            init = (
                self.transforms[int(orient.transform_index[j])]
                if np.isfinite(orient.score[j])
                else Transform(0.0, 0.0, 0.0)
            )
            m = match_local(q_local, d_local, init)
            s_minu.append(m.s_minu if (m.n_query and m.n_stored) else None)
            s_rc.append(m.s_rc)
            n_pairs.append(m.n_pairs)
            align.append(m.transform.as_list())
            s_tri.append(triangle_shape_score(q_local.get("triangles", []), d_local.get("triangles", [])))
        vote_values = {
            "orientation": cand_sim,
            "minutiae": np.array([_num(x) for x in s_minu]),
            "ridge_count": np.array([_num(x) for x in s_rc]),
            "triangles": np.array([_num(x) for x in s_tri]),
        }
        votes, score, count = rank_fusion(vote_values)  # step 6
        final = np.lexsort((-cand_sim, -score))  # mean vote desc, ties -> higher sim
        all_values = {**vote_values, **g_values}

        def make(k: int, j: int) -> Candidate:
            cid = None if cand_cids[j] < 0 else int(cand_cids[j])
            return Candidate(
                rank=k + 1,
                id=cand_ids[j],
                path=cand_paths[j],
                score=float(score[j]),
                cluster_id=cid,
                sim=float(cand_sim[j]),
                tier1_rank=j + 1,
                values={f: _nan_to_none(v[j]) for f, v in all_values.items()},
                votes={f: _nan_to_none(v[j]) for f, v in votes.items()},
                n_votes=int(count[j]),
                n_pairs=n_pairs[j],
            )

        ranked = [make(k, int(j)) for k, j in enumerate(final)]
        tr = [{**c.as_dict(), "alignment": align[(c.tier1_rank or 1) - 1]} for c in ranked]
        return ranked[: cfg.top_k], {"tier2": tr}


def _raw_orientation_vector(q: dict[str, Any]) -> np.ndarray:
    """orientation_vector before normalisation (only for the trace / report)."""
    g = q["global_features"]
    theta = np.radians(np.asarray(g["orientation_field"], dtype=np.float64))
    rel_raw = g.get("orientation_reliability")
    if rel_raw is None:
        w = np.ones((12, 12), dtype=np.float64)
    else:
        w_arr = np.asarray(rel_raw, dtype=np.float64)
        w = w_arr if w_arr.shape == (12, 12) else np.ones((12, 12), dtype=np.float64)
    return np.concatenate([(w * np.cos(2 * theta)).ravel(), (w * np.sin(2 * theta)).ravel()])
