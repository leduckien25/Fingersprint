"""Feature vectorization, PCA compression, K-Means++ clustering, and cluster prediction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import rotate as ndimage_rotate
from scipy.spatial.distance import cdist

from .models import FingerprintFeatures


@dataclass(slots=True)
class ClusterModel:
    """Trained standardization, PCA projection, and K-Means centroids for cluster assignment."""

    k: int
    ori_mean: list[float]
    ori_std: list[float]
    ori_pca_components: list[list[float]]
    meta_mean: list[float]
    meta_std: list[float]
    ori_weight: float
    global_weight: float
    local_weight: float
    centroids: list[list[float]]
    silhouette_score: float
    inertia: float
    # "mixed": PCA(orientation rotated by alignment axis) + pattern/core/minutiae statistics (original).
    # "orientation": the same orientation-field vector the search compares (see orientation_vector), so
    #                "nearest centroid" agrees with "most similar print" and clusters can index the search.
    method: str = "mixed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "k": self.k,
            "ori_mean": self.ori_mean,
            "ori_std": self.ori_std,
            "ori_pca_components": self.ori_pca_components,
            "meta_mean": self.meta_mean,
            "meta_std": self.meta_std,
            "ori_weight": self.ori_weight,
            "global_weight": self.global_weight,
            "local_weight": self.local_weight,
            "centroids": self.centroids,
            "silhouette_score": self.silhouette_score,
            "inertia": self.inertia,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClusterModel":
        return cls(
            k=int(data["k"]),
            ori_mean=[float(v) for v in data["ori_mean"]],
            ori_std=[float(v) for v in data["ori_std"]],
            ori_pca_components=[[float(x) for x in row] for row in data["ori_pca_components"]],
            meta_mean=[float(v) for v in data["meta_mean"]],
            meta_std=[float(v) for v in data["meta_std"]],
            ori_weight=float(data["ori_weight"]),
            global_weight=float(data["global_weight"]),
            local_weight=float(data["local_weight"]),
            centroids=[[float(x) for x in row] for row in data["centroids"]],
            silhouette_score=float(data["silhouette_score"]),
            inertia=float(data["inertia"]),
            method=str(data.get("method", "mixed")),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ClusterModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _as_dict(features: FingerprintFeatures | dict[str, Any]) -> dict[str, Any]:
    return features.to_dict() if isinstance(features, FingerprintFeatures) else features


def _parse_orientation(gf: dict[str, Any]) -> np.ndarray:
    ori = gf.get("orientation_field")
    if isinstance(ori, dict):
        ori = ori.get("angles_deg", [])
    arr = np.asarray(ori, dtype=np.float64)
    if arr.shape != (12, 12):
        padded = np.zeros((12, 12), dtype=np.float64)
        if arr.ndim == 2 and arr.size > 0:
            r = min(12, arr.shape[0])
            c = min(12, arr.shape[1])
            padded[:r, :c] = arr[:r, :c]
        return padded
    return arr


def _parse_pattern_code(gf: dict[str, Any]) -> int | None:
    pat = gf.get("pattern_class")
    if isinstance(pat, dict):
        pat = pat.get("code")
    return int(pat) if pat in (0, 1, 2) else None


def _parse_alignment_angle(gf: dict[str, Any]) -> float | None:
    align = gf.get("alignment_axis")
    if isinstance(align, dict):
        align = align.get("angle_deg")
    return float(align) if align is not None else None


def _parse_point(pt: Any) -> tuple[float, float] | None:
    if pt is None:
        return None
    if isinstance(pt, dict):
        if "x" in pt and "y" in pt:
            return float(pt["x"]), float(pt["y"])
        return None
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        return float(pt[0]), float(pt[1])
    return None


def _parse_singular_points(gf: dict[str, Any]) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    sp = gf.get("singular_points", {})
    core = _parse_point(sp.get("core"))
    if core is None and sp.get("cores"):
        core = _parse_point(sp["cores"][0])
    delta = _parse_point(sp.get("delta"))
    if delta is None and sp.get("deltas"):
        delta = _parse_point(sp["deltas"][0])
    return core, delta


def _parse_minutiae(lf: dict[str, Any]) -> list[tuple[float, float, int]]:
    raw = lf.get("minutiae", [])
    if isinstance(raw, dict):
        raw = raw.get("points", [])
    out: list[tuple[float, float, int]] = []
    for item in raw:
        if isinstance(item, dict):
            out.append((float(item["x"]), float(item["y"]), int(item["type"])))
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            out.append((float(item[0]), float(item[1]), int(item[2])))
    return out


def _parse_triangles(lf: dict[str, Any]) -> list[list[float]]:
    raw = lf.get("triangles", [])
    if isinstance(raw, dict):
        raw = raw.get("items", [])
    out: list[list[float]] = []
    for item in raw:
        if isinstance(item, dict):
            if "vector_9" in item:
                out.append([float(v) for v in item["vector_9"]])
            elif all(k in item for k in ("sides_px", "angles_deg", "types")):
                out.append([float(v) for v in (*item["sides_px"], *item["angles_deg"], *item["types"])])
        elif isinstance(item, (list, tuple)) and len(item) == 9:
            out.append([float(v) for v in item])
    return out


def _parse_ridge_counts(lf: dict[str, Any]) -> list[int]:
    raw = lf.get("ridge_counts", [])
    if isinstance(raw, dict):
        raw = raw.get("items", [])
    out: list[int] = []
    for item in raw:
        val = item.get("ridge_count") if isinstance(item, dict) else (item[2] if len(item) >= 3 else None)
        if val is not None:
            out.append(int(val))
    return out


def _rotate_double_angle_field(angles_deg: np.ndarray, align_deg: float | None) -> np.ndarray:
    """Align the 12x12 orientation field to a canonical 90-deg axis and encode as (cos 2t, sin 2t)."""
    theta_rad = np.radians(angles_deg)
    cos2 = np.cos(2.0 * theta_rad)
    sin2 = np.sin(2.0 * theta_rad)

    if align_deg is not None:
        # Rotate fingerprint so its alignment axis points vertically (90 deg).
        delta_deg = 90.0 - align_deg
        delta_rad = math.radians(delta_deg)
        cos_d = math.cos(2.0 * delta_rad)
        sin_d = math.sin(2.0 * delta_rad)

        cos2_rot = cos2 * cos_d - sin2 * sin_d
        sin2_rot = sin2 * cos_d + cos2 * sin_d

        cos2 = ndimage_rotate(cos2_rot, angle=-delta_deg, reshape=False, order=1, mode="nearest")
        sin2 = ndimage_rotate(sin2_rot, angle=-delta_deg, reshape=False, order=1, mode="nearest")

    return np.concatenate([cos2.ravel(), sin2.ravel()]).astype(np.float64)


def _rotate_point_around_center(
    pt: tuple[float, float],
    align_deg: float | None,
    cx: float = 48.0,
    cy: float = 51.5,
) -> tuple[float, float]:
    dx = pt[0] - cx
    dy = pt[1] - cy
    if align_deg is None:
        return dx, dy
    delta_rad = math.radians(90.0 - align_deg)
    c, s = math.cos(delta_rad), math.sin(delta_rad)
    return dx * c - dy * s, dx * s + dy * c


def extract_raw_feature_blocks(
    features: FingerprintFeatures | dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (orientation_288, global_10, local_19) numeric feature blocks."""
    doc = _as_dict(features)
    gf = doc.get("global_features", {})
    lf = doc.get("local_features", {})

    angles = _parse_orientation(gf)
    align_deg = _parse_alignment_angle(gf)
    ori_vec = _rotate_double_angle_field(angles, align_deg)

    pat_code = _parse_pattern_code(gf)
    pat_onehot = [
        1.0 if pat_code == 0 else 0.0,
        1.0 if pat_code == 1 else 0.0,
        1.0 if pat_code == 2 else 0.0,
        1.0 if pat_code is None else 0.0,
    ]
    core, delta = _parse_singular_points(gf)
    has_core = 1.0 if core is not None else 0.0
    has_delta = 1.0 if delta is not None else 0.0
    if core is not None:
        rx, ry = _rotate_point_around_center(core, align_deg)
        core_dx, core_dy = rx / 48.0, ry / 51.5
    else:
        core_dx, core_dy = 0.0, 0.0

    if core is not None and delta is not None:
        cd_dist = math.hypot(delta[0] - core[0], delta[1] - core[1]) / 100.0
    else:
        cd_dist = 0.0

    align_norm = (align_deg / 180.0) if align_deg is not None else 0.5
    global_vec = np.array(
        [*pat_onehot, has_core, has_delta, core_dx, core_dy, cd_dist, align_norm],
        dtype=np.float64,
    )

    minutiae = _parse_minutiae(lf)
    n_min = len(minutiae)
    if n_min > 0:
        end_ratio = sum(1 for _, _, t in minutiae if t == 0) / n_min
        bif_ratio = 1.0 - end_ratio
    else:
        end_ratio, bif_ratio = 0.0, 0.0

    ridge_vals = _parse_ridge_counts(lf)
    if ridge_vals:
        rc_arr = np.asarray(ridge_vals, dtype=np.float64)
        rc_mean = float(np.mean(rc_arr)) / 10.0
        rc_std = float(np.std(rc_arr)) / 5.0
        rc_med = float(np.median(rc_arr)) / 10.0
    else:
        rc_mean, rc_std, rc_med = 0.0, 0.0, 0.0

    triangles = _parse_triangles(lf)
    if triangles:
        tri_arr = np.asarray(triangles, dtype=np.float64)
        sides = tri_arr[:, 0:3] / 30.0
        angles_tri = tri_arr[:, 3:6] / 180.0
        types_sum = np.sum(tri_arr[:, 6:9], axis=1).astype(int)
        type_hist = [float(np.mean(types_sum == b)) for b in (0, 1, 2, 3)]
        aspect = float(np.mean(tri_arr[:, 0] / np.maximum(tri_arr[:, 2], 1e-6)))
        tri_stats = [
            *np.mean(sides, axis=0).tolist(),
            *np.std(sides, axis=0).tolist(),
            float(np.mean(angles_tri[:, 0])),
            float(np.mean(angles_tri[:, 2])),
            *type_hist,
            aspect,
        ]
    else:
        tri_stats = [0.0] * 13

    local_vec = np.array(
        [n_min / 100.0, end_ratio, bif_ratio, rc_mean, rc_std, rc_med, *tri_stats],
        dtype=np.float64,
    )
    return ori_vec, global_vec, local_vec


def orientation_vector(features: FingerprintFeatures | dict[str, Any]) -> np.ndarray:
    """288-d vector [w·cos 2θ, w·sin 2θ] of the 12×12 orientation field, L2-normalised.

    w = orientation_reliability (0 on background blocks, see orientation.py), no rotation by the
    alignment axis. The dot product of two such vectors is the reliability-weighted mean of
    cos(2Δθ) – the agreement the search uses in Stage 1 – so clusters group prints whose ridge flow
    looks alike as seen in the image.
    """
    gf = _as_dict(features).get("global_features", {})
    theta = np.radians(_parse_orientation(gf))
    rel_raw = gf.get("orientation_reliability")
    if rel_raw is None:
        w = np.ones((12, 12), dtype=np.float64)
    else:
        rel = np.asarray(rel_raw, dtype=np.float64)
        w = rel if rel.shape == (12, 12) else np.ones((12, 12), dtype=np.float64)
    vec = np.concatenate([(w * np.cos(2 * theta)).ravel(), (w * np.sin(2 * theta)).ravel()])
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _safe_l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat, dtype=np.float64), where=norms > 1e-9)


def _kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centers[0] = X[first_idx]
    closest_sq = np.sum((X - centers[0]) ** 2, axis=1)

    for c in range(1, k):
        total = float(np.sum(closest_sq))
        if total <= 1e-12:
            centers[c] = X[int(rng.integers(0, n))]
        else:
            probs = closest_sq / total
            idx = int(rng.choice(n, p=probs))
            centers[c] = X[idx]
        dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, dist_sq)
    return centers


def _run_kmeans(
    X: np.ndarray,
    k: int,
    *,
    n_init: int = 10,
    max_iter: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run K-Means++ with multiple restarts and return (labels, centroids, inertia)."""
    n = X.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= {n}, got {k}")

    rng = np.random.default_rng(seed)
    best_labels = np.zeros(n, dtype=int)
    best_centroids = X[:k].copy()
    best_inertia = float("inf")

    for _ in range(max(1, n_init)):
        centroids = _kmeans_plus_plus_init(X, k, rng)
        labels = np.zeros(n, dtype=int)
        for _step in range(max_iter):
            dists = cdist(X, centroids, metric="euclidean")
            new_labels = np.argmin(dists, axis=1)
            new_centroids = np.empty_like(centroids)
            for cid in range(k):
                members = X[new_labels == cid]
                if len(members) > 0:
                    new_centroids[cid] = np.mean(members, axis=0)
                else:
                    # Re-seed empty cluster to the farthest point from current centroids
                    min_d = np.min(dists, axis=1)
                    new_centroids[cid] = X[int(np.argmax(min_d))]
            if np.array_equal(new_labels, labels) and np.allclose(new_centroids, centroids, atol=1e-6):
                labels = new_labels
                centroids = new_centroids
                break
            labels = new_labels
            centroids = new_centroids

        final_dists = cdist(X, centroids, metric="euclidean")
        inertia = float(np.sum(final_dists[np.arange(n), labels] ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids

    return best_labels, best_centroids, best_inertia


def compute_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean Silhouette Coefficient across all samples."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(X):
        return 0.0

    dist_mat = cdist(X, X, metric="euclidean")
    n = len(X)
    scores = np.zeros(n, dtype=np.float64)

    for i in range(n):
        own = labels[i]
        own_mask = labels == own
        own_count = int(np.sum(own_mask))
        a_i = float(np.sum(dist_mat[i, own_mask]) / (own_count - 1)) if own_count > 1 else 0.0

        b_i = float("inf")
        for other in unique_labels:
            if other == own:
                continue
            other_mask = labels == other
            b_val = float(np.mean(dist_mat[i, other_mask]))
            if b_val < b_i:
                b_i = b_val

        denom = max(a_i, b_i)
        scores[i] = ((b_i - a_i) / denom) if denom > 1e-12 else 0.0

    return float(np.mean(scores))


def _transform_blocks(
    ori_mat: np.ndarray,
    global_mat: np.ndarray,
    local_mat: np.ndarray,
    ori_mean: np.ndarray,
    ori_std: np.ndarray,
    pca_components: np.ndarray,
    meta_mean: np.ndarray,
    meta_std: np.ndarray,
    ori_weight: float,
    global_weight: float,
    local_weight: float,
) -> np.ndarray:
    ori_z = (ori_mat - ori_mean) / ori_std
    ori_pca = _safe_l2_normalize_rows(ori_z @ pca_components.T) * ori_weight

    meta_mat = np.hstack([global_mat, local_mat])
    meta_z = (meta_mat - meta_mean) / meta_std
    g_dim = global_mat.shape[1]
    global_part = _safe_l2_normalize_rows(meta_z[:, :g_dim]) * global_weight
    local_part = _safe_l2_normalize_rows(meta_z[:, g_dim:]) * local_weight
    return np.hstack([ori_pca, global_part, local_part])


def fit_clusters(
    records: list[FingerprintFeatures | dict[str, Any]],
    *,
    k: int | None = None,
    k_min: int = 4,
    k_max: int = 12,
    pca_dims: int = 16,
    ori_weight: float = 1.5,
    global_weight: float = 1.5,
    local_weight: float = 1.0,
    n_init: int = 12,
    seed: int = 42,
    method: str = "mixed",
) -> tuple[ClusterModel, list[int], list[dict[str, Any]]]:
    """Fit feature vectors + K-Means++ across records.

    method="mixed" (default): PCA of the orientation field + weighted global/local statistics.
    method="orientation": orientation_vector() only – the representation used by the search, for
    cluster-based (multi-probe) retrieval.
    When k is None, evaluates k in [k_min, k_max] and picks the highest Silhouette score.
    Returns (ClusterModel, cluster_ids_per_record, k_sweep_metrics).
    """
    n = len(records)
    if n < 2:
        raise ValueError(f"Need at least 2 records to cluster, got {n}")
    if method not in ("mixed", "orientation"):
        raise ValueError(f"Unknown clustering method: {method!r}")

    if method == "orientation":
        X = np.vstack([orientation_vector(rec) for rec in records])
        ori_mean = ori_std = meta_mean = meta_std = np.zeros(0)
        pca_components = np.zeros((0, 0))
        ori_weight = global_weight = local_weight = 0.0
    else:
        ori_list, global_list, local_list = [], [], []
        for rec in records:
            o, g, l = extract_raw_feature_blocks(rec)
            ori_list.append(o)
            global_list.append(g)
            local_list.append(l)

        ori_mat = np.vstack(ori_list)
        global_mat = np.vstack(global_list)
        local_mat = np.vstack(local_list)

        ori_mean = np.mean(ori_mat, axis=0)
        ori_std = np.where(np.std(ori_mat, axis=0) > 1e-8, np.std(ori_mat, axis=0), 1.0)
        ori_z = (ori_mat - ori_mean) / ori_std

        n_comp = min(pca_dims, n, ori_z.shape[1])
        _, _, vt = np.linalg.svd(ori_z, full_matrices=False)
        pca_components = vt[:n_comp]

        meta_mat = np.hstack([global_mat, local_mat])
        meta_mean = np.mean(meta_mat, axis=0)
        meta_std = np.where(np.std(meta_mat, axis=0) > 1e-8, np.std(meta_mat, axis=0), 1.0)

        X = _transform_blocks(
            ori_mat,
            global_mat,
            local_mat,
            ori_mean,
            ori_std,
            pca_components,
            meta_mean,
            meta_std,
            ori_weight,
            global_weight,
            local_weight,
        )

    sweep_metrics: list[dict[str, Any]] = []
    if k is not None:
        k_use = min(max(1, k), n)
        labels, centroids, inertia = _run_kmeans(X, k_use, n_init=n_init, seed=seed)
        sil = compute_silhouette_score(X, labels)
        sweep_metrics.append({"k": k_use, "silhouette_score": round(sil, 4), "inertia": round(inertia, 4)})
    else:
        lo = max(2, min(k_min, n - 1))
        hi = max(lo, min(k_max, n - 1))
        best_sil = -2.0
        labels = np.zeros(n, dtype=int)
        centroids = X[:lo]
        inertia = 0.0
        k_use = lo
        for cand_k in range(lo, hi + 1):
            cand_labels, cand_centroids, cand_inertia = _run_kmeans(X, cand_k, n_init=n_init, seed=seed)
            sil = compute_silhouette_score(X, cand_labels)
            sweep_metrics.append(
                {"k": cand_k, "silhouette_score": round(sil, 4), "inertia": round(cand_inertia, 4)}
            )
            if sil > best_sil:
                best_sil = sil
                k_use = cand_k
                labels = cand_labels
                centroids = cand_centroids
                inertia = cand_inertia
        sil = best_sil

    model = ClusterModel(
        k=k_use,
        ori_mean=ori_mean.tolist(),
        ori_std=ori_std.tolist(),
        ori_pca_components=pca_components.tolist(),
        meta_mean=meta_mean.tolist(),
        meta_std=meta_std.tolist(),
        ori_weight=ori_weight,
        global_weight=global_weight,
        local_weight=local_weight,
        centroids=centroids.tolist(),
        silhouette_score=round(sil, 4),
        inertia=round(inertia, 4),
        method=method,
    )
    return model, [int(lbl) for lbl in labels], sweep_metrics


def vectorize_for_model(features: FingerprintFeatures | dict[str, Any], model: ClusterModel) -> np.ndarray:
    """Project 1 fingerprint record into the trained clustering vector space."""
    if model.method == "orientation":
        return orientation_vector(features)
    ori_vec, global_vec, local_vec = extract_raw_feature_blocks(features)
    X = _transform_blocks(
        ori_vec[None, :],
        global_vec[None, :],
        local_vec[None, :],
        np.asarray(model.ori_mean, dtype=np.float64),
        np.asarray(model.ori_std, dtype=np.float64),
        np.asarray(model.ori_pca_components, dtype=np.float64),
        np.asarray(model.meta_mean, dtype=np.float64),
        np.asarray(model.meta_std, dtype=np.float64),
        model.ori_weight,
        model.global_weight,
        model.local_weight,
    )
    return X[0]


def predict_clusters(
    features: FingerprintFeatures | dict[str, Any],
    model: ClusterModel,
    *,
    top_m: int = 1,
) -> list[tuple[int, float]]:
    """Return the top_m closest (cluster_id, distance) pairs for an input fingerprint."""
    vec = vectorize_for_model(features, model)
    centroids = np.asarray(model.centroids, dtype=np.float64)
    dists = np.linalg.norm(centroids - vec[None, :], axis=1)
    order = np.argsort(dists)[: max(1, min(top_m, len(dists)))]
    return [(int(idx), round(float(dists[idx]), 4)) for idx in order]
