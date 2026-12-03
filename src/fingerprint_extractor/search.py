"""Part 4: query-by-example search engine (new fingerprint image -> 5 most similar stored prints).

Two tiers, "from global to local" (report section 2.3), on top of the vector database + cluster index
of Lecture 7 (Vector database and Clustering):

    Offline (scripts/cluster_dataset.py)
        every stored print -> orientation vector v (288 values, |v| = 1); K-Means (k = 8) -> cluster_id + centroids

    Query (this module)
        1. extract the features of the query image (kept in RAM, never stored)
        2. v_q = orientation_vector(query)
        3. d_k = |v_q - c_k| to the 8 centroids -> probe the 3 nearest clusters (multi-probe)
        4. Tier 1 (global): sim(q, d) = cosine(v_q, v_d) for every print of the probed clusters
        5. keep the N = 30 prints with the highest sim as candidates
        6. Tier 2 (local, matching.py): for each candidate S_minu (minutiae paired after alignment),
           S_rc (ridge counts of the paired minutiae), S_tri (same-shape k-NN triangles);
           orientation (sim), minutiae, ridge count and triangles each rank the candidates and vote
           (rank_fusion); a feature that cannot be determined gives no vote; score = mean vote
           -> sort descending -> top 5. No weights: every feature has one vote.
        Pattern class, core, delta and alignment axis are shown with the results, they do not vote:
        they are computed from the orientation field (which votes) and are often undetermined.

    v = [r_1 cos 2θ_1, ..., r_144 cos 2θ_144, r_1 sin 2θ_1, ..., r_144 sin 2θ_144] / norm, θ_k = ridge direction
    of block k, r_k = its reliability (0 for background blocks), section 2.1a.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .clustering import ClusterModel, orientation_vector
from .matching import (OrientationDB, Transform, match_local, orientation_arrays, orientation_search,
                       rank_fusion, transform_grid, triangle_shape_score)
from .config import ExtractionConfig
from .pipeline import extract_features, extract_features_from_array

GLOBAL_FIELDS = ("id", "path", "global_features", "cluster_id")
CLUSTER_META_ID = "kmeans_model"


# --------------------------------------------------------------------------------------------
# Feature stores
# --------------------------------------------------------------------------------------------
class FeatureStore(Protocol):
    def load_global(self) -> list[dict[str, Any]]: ...
    def load_cluster_model(self) -> dict[str, Any] | None: ...
    def load_local(self, ids: list[str]) -> dict[str, dict[str, Any]]: ...


class MongoFeatureStore:
    """Reads features from the MongoDB collection built by scripts/import_mongodb.py."""

    def __init__(self, uri: str, db: str = "fingerprint_db", collection: str = "fingerprints",
                 timeout_ms: int = 10000) -> None:
        from pymongo import MongoClient

        self._client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)
        self._col = self._client[db][collection]
        self._meta = self._client[db]["cluster_meta"]

    def load_global(self) -> list[dict[str, Any]]:
        projection = {"_id": 0, "id": 1, "path": 1, "global_features": 1, "cluster_id": 1}
        return list(self._col.find({}, projection).sort("id", 1))

    def load_cluster_model(self) -> dict[str, Any] | None:
        """K-Means model written by scripts/cluster_dataset.py --save-to-mongodb (cluster_meta)."""
        return self._meta.find_one({"_id": CLUSTER_META_ID}, {"_id": 0})

    def load_local(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """local_features of the Stage-2 candidates only (one query, uses the unique index on id)."""
        cur = self._col.find({"id": {"$in": list(ids)}}, {"_id": 0, "id": 1, "local_features": 1})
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
        self._docs = {}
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

    def load_global(self) -> list[dict[str, Any]]:
        return [{k: self._docs[i].get(k) for k in GLOBAL_FIELDS} for i in sorted(self._docs)]

    def load_cluster_model(self) -> dict[str, Any] | None:
        path = self._cluster_dir / "cluster_model.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def load_local(self, ids: list[str]) -> dict[str, dict[str, Any]]:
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
    score: float                 # final similarity in [0, 1]: mean of the votes (cosine sim for fusion "cosine")
    cluster_id: int | None = None
    sim: float | None = None     # Tier 1: cosine of the orientation vectors
    tier1_rank: int | None = None             # rank by sim among the probed prints
    # comparison value per feature (None = undetermined for this pair):
    # orientation = sim, pattern_class = 1 same / 0 different, core / delta = distance in px,
    # alignment_axis = angle difference in degrees, minutiae = S_minu, ridge_count = S_rc, triangles = S_tri
    values: dict[str, float | None] = field(default_factory=dict)
    votes: dict[str, float | None] = field(default_factory=dict)   # vote in [0, 1] of each feature used
    n_votes: int = 0
    n_pairs: int | None = None   # paired minutiae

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
    clusters: dict[str, Any] | None = None     # which clusters were searched (None = whole database)
    trace: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"results": [c.as_dict() for c in self.results], "clusters": self.clusters, "trace": self.trace}


def _point(p: Any) -> list[float]:
    return [float(p[0]), float(p[1])] if p is not None else [np.nan, np.nan]


def _num(x: Any) -> float:
    return np.nan if x is None else float(x)


def _nan_to_none(x: float) -> float | None:
    return None if not np.isfinite(x) else float(x)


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
        docs = store.load_global()
        self.ids = [d["id"] for d in docs]
        self.paths = [d.get("path") or f"{d['id']}.BMP" for d in docs]
        self.vectors = np.vstack([orientation_vector(d) for d in docs])          # (N, 288), unit rows
        self.cluster_id = np.array([-1 if d.get("cluster_id") is None else int(d["cluster_id"]) for d in docs])
        # the other global features (NaN = undetermined)
        gfs = [d["global_features"] for d in docs]
        self.pattern_class = np.array([_num(g.get("pattern_class")) for g in gfs])
        self.core = np.array([_point((g.get("singular_points") or {}).get("core")) for g in gfs]).reshape(-1, 2)
        self.delta = np.array([_point((g.get("singular_points") or {}).get("delta")) for g in gfs]).reshape(-1, 2)
        self.axis = np.array([_num(g.get("alignment_axis")) for g in gfs])
        self.orient_db = OrientationDB.from_global_docs(docs)                     # start alignment (Tier 2)
        self.load_seconds = time.perf_counter() - t0
        self.cluster_model, self.cluster_note = self._load_cluster_model()
        c = self.config
        self.transforms = transform_grid(c.align_rotation, c.align_rotation_step, c.align_shift, c.align_shift_step)

    def __len__(self) -> int:
        return len(self.ids)

    # -- clusters --------------------------------------------------------------------------------
    def _load_cluster_model(self) -> tuple[ClusterModel | None, str]:
        """Use the stored K-Means model only if it clusters orientation_vector and every print has a
        cluster_id from it; otherwise compare with the whole database (and say why)."""
        loader = getattr(self.store, "load_cluster_model", None)
        raw = loader() if loader else None
        if not raw:
            return None, "chưa có mô hình phân cụm -> so với toàn bộ CSDL"
        model = ClusterModel.from_dict(raw)
        if model.method != "orientation":
            return None, f"mô hình phân cụm '{model.method}' không dùng để tìm kiếm -> so với toàn bộ CSDL"
        if len(self.cluster_id) == 0 or self.cluster_id.min() < 0 or self.cluster_id.max() >= model.k:
            return None, "có ảnh chưa được gán cụm -> so với toàn bộ CSDL"
        return model, f"K-Means k={model.k}, dò {self.config.n_probe} cụm gần nhất"

    def probe_clusters(self, v_q: np.ndarray) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Rows of the prints to compare: those of the n_probe nearest clusters (all rows without clusters)."""
        if self.cluster_model is None or not self.config.use_clusters:
            return np.arange(len(self.ids)), None
        m = self.cluster_model
        centroids = np.asarray(m.centroids, dtype=np.float64)
        dist = np.linalg.norm(centroids - v_q[None, :], axis=1)                    # d_k = |v_q - c_k|
        order = np.argsort(dist, kind="stable")
        probed = [int(k) for k in order[: self.config.n_probe]]
        rows = np.flatnonzero(np.isin(self.cluster_id, probed))
        info = {"k": m.k, "probed": probed,
                "distances": [[int(k), round(float(dist[k]), 4)] for k in order],
                "sizes": np.bincount(self.cluster_id, minlength=m.k).tolist(),
                "n_searched": int(len(rows)), "n_total": len(self.ids)}
        return rows, info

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

    def global_values(self, q: dict[str, Any], rows: np.ndarray, sim: np.ndarray) -> dict[str, np.ndarray]:
        """Comparison value of every global feature for the prints at `rows` (NaN = undetermined).

        orientation    sim (cosine of the orientation vectors)
        pattern_class  1 same class, 0 different
        core, delta    distance between the two points in px
        alignment_axis angle difference in degrees, in [0, 90]
        """
        g = q["global_features"]
        sp = g.get("singular_points") or {}
        qc, qd = _point(sp.get("core")), _point(sp.get("delta"))
        q_cls, q_axis = _num(g.get("pattern_class")), _num(g.get("alignment_axis"))
        cls = self.pattern_class[rows]
        same = np.where(np.isfinite(cls) & np.isfinite(q_cls), (cls == q_cls).astype(np.float64), np.nan)
        diff = np.abs(self.axis[rows] - q_axis) % 180.0
        return {
            "orientation": sim,
            "pattern_class": same,
            "core": np.hypot(self.core[rows, 0] - qc[0], self.core[rows, 1] - qc[1]),
            "delta": np.hypot(self.delta[rows, 0] - qd[0], self.delta[rows, 1] - qd[1]),
            "alignment_axis": np.minimum(diff, 180.0 - diff),
        }

    def search_features(self, q: dict[str, Any], *, with_trace: bool = True) -> SearchResult:
        cfg = self.config
        t0 = time.perf_counter()
        v_q = orientation_vector(q)                                                # step 2
        t1 = time.perf_counter()
        rows, cluster_info = self.probe_clusters(v_q)                               # step 3
        t2 = time.perf_counter()
        sim = self.vectors[rows] @ v_q                                              # step 4: cosine (unit vectors)
        order = np.argsort(-sim, kind="stable")                                     # Tier 1 ranking
        g_values = self.global_values(q, rows, sim)                                 # shown with the results
        t3 = time.perf_counter()
        trace: dict[str, Any] = {}
        if cfg.fusion == "cosine":
            top = [self._candidate(k + 1, int(rows[j]), float(sim[j]), sim=float(sim[j]), tier1_rank=k + 1,
                                   values={f: _nan_to_none(v[j]) for f, v in g_values.items()})
                   for k, j in enumerate(order[: cfg.top_k])]
        else:
            cand = order[: cfg.n_candidates]                                        # step 5: N candidates
            top, trace = self._tier2(q, rows[cand], sim[cand], {f: v[cand] for f, v in g_values.items()})
        t4 = time.perf_counter()
        if not with_trace:
            return SearchResult(results=top, clusters=cluster_info, trace={})
        trace.update({
            "fusion": cfg.fusion,
            "query_vector_norm_before": float(np.linalg.norm(_raw_orientation_vector(q))),
            "n_blocks_used": int(np.sum(np.asarray(q["global_features"].get("orientation_reliability", [])) > 0)),
            "n_minutiae": len((q.get("local_features") or {}).get("minutiae", [])),
            "tier1": [{"rank": k + 1, "id": self.ids[rows[j]], "sim": round(float(sim[j]), 4),
                       "cluster_id": int(self.cluster_id[rows[j]])} for k, j in enumerate(order[: cfg.n_candidates])],
            "clusters": cluster_info or self.cluster_note,
            "n_stored": len(self.ids),
            "timing_ms": {"vector": round(1000 * (t1 - t0), 2), "probe": round(1000 * (t2 - t1), 2),
                          "tier1": round(1000 * (t3 - t2), 2), "tier2": round(1000 * (t4 - t3), 2)},
        })
        return SearchResult(results=top, clusters=cluster_info, trace=trace)

    def _candidate(self, rank: int, row: int, score: float, **kw: Any) -> Candidate:
        cid = None if self.cluster_id[row] < 0 else int(self.cluster_id[row])
        return Candidate(rank=rank, id=self.ids[row], path=self.paths[row], score=score, cluster_id=cid, **kw)

    def _tier2(self, q: dict[str, Any], cand_rows: np.ndarray, cand_sim: np.ndarray,
               g_values: dict[str, np.ndarray]) -> tuple[list[Candidate], dict[str, Any]]:
        """Tier 2: compare the query with the N candidates on the local features, then every feature votes."""
        cfg = self.config
        cand_ids = [self.ids[r] for r in cand_rows]
        local = self.store.load_local(cand_ids)                                     # one query: id $in [...]
        q_local = q.get("local_features") or {}
        # start alignment per candidate: best rotation/shift of the orientation field
        q_theta, q_w = orientation_arrays(q["global_features"])
        orient = orientation_search(q_theta, q_w, self.orient_db.subset(cand_rows), self.transforms)
        s_minu, s_rc, s_tri, n_pairs, align = [], [], [], [], []
        for j, doc_id in enumerate(cand_ids):
            d_local = local.get(doc_id, {})
            init = (self.transforms[int(orient.transform_index[j])] if np.isfinite(orient.score[j])
                    else Transform(0.0, 0.0, 0.0))
            m = match_local(q_local, d_local, init)
            s_minu.append(m.s_minu if (m.n_query and m.n_stored) else None)
            s_rc.append(m.s_rc)
            n_pairs.append(m.n_pairs)
            align.append(m.transform.as_list())
            s_tri.append(triangle_shape_score(q_local.get("triangles", []), d_local.get("triangles", [])))
        vote_values = {"orientation": cand_sim,
                       "minutiae": np.array([_num(x) for x in s_minu]),
                       "ridge_count": np.array([_num(x) for x in s_rc]),
                       "triangles": np.array([_num(x) for x in s_tri])}
        votes, score, count = rank_fusion(vote_values)                              # step 6
        final = np.lexsort((-cand_sim, -score))               # mean vote desc, ties -> higher sim
        all_values = {**vote_values, **g_values}

        def make(k: int, j: int) -> Candidate:
            return self._candidate(
                k + 1, int(cand_rows[j]), float(score[j]), sim=float(cand_sim[j]), tier1_rank=j + 1,
                values={f: _nan_to_none(v[j]) for f, v in all_values.items()},
                votes={f: _nan_to_none(v[j]) for f, v in votes.items()}, n_votes=int(count[j]),
                n_pairs=n_pairs[j])

        ranked = [make(k, int(j)) for k, j in enumerate(final)]
        tr = [{**c.as_dict(), "alignment": align[c.tier1_rank - 1]} for c in ranked]
        return ranked[: cfg.top_k], {"tier2": tr}


def _raw_orientation_vector(q: dict[str, Any]) -> np.ndarray:
    """orientation_vector before normalisation (only for the trace / report)."""
    g = q["global_features"]
    theta = np.radians(np.asarray(g["orientation_field"], dtype=np.float64))
    w = np.asarray(g.get("orientation_reliability", np.ones((12, 12))), dtype=np.float64)
    return np.concatenate([(w * np.cos(2 * theta)).ravel(), (w * np.sin(2 * theta)).ravel()])
