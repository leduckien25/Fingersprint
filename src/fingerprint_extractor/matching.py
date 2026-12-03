"""Part 4: comparing a query fingerprint with stored candidates, feature by feature.

Used by search.py (two-stage search, report section 2.3: the global set groups prints by shape, the
local set tells apart prints whose global structure is nearly identical):

    Stage 1  cosine of orientation vectors inside the probed clusters -> N candidates   (search.py)
    Stage 2  for each candidate d, one similarity per local feature (this module):
        alignment : orientation_search (rotation +-30 deg, shift +-12 px) gives a start transform,
                    refine_alignment refines it with Hough voting over minutia pairs
        S_minu    = n_pairs^2 / (n_q * n_d), pairs = same type, <= 6 px apart after alignment (2.2a)
        S_rc      = share of the query's neighbour pairs whose ridge count is confirmed (2.2c)
        S_tri     = share of triangles (of both prints) with a same-shape triangle in the other print (2.2b):
                    same vertex types, every side within 2 px (shape is rotation/shift invariant)
    Fusion   rank_fusion: every feature (orientation, minutiae, ridge count, triangles) ranks the
             N candidates; the final order is the mean rank (Borda count). No weights: each feature
             has one vote and the scales of the similarities do not matter.

Older helpers (fuse, combine_scores, local_score, ...) are kept for the unit tests only.

Coordinates follow the extractor: x = column, y = row (y axis points down), angles in [0, 180).
A transform (phi, tx, ty) maps a query point p to  R(phi) (p - c) + c + t,  c = (48, 48),
and a query ridge angle theta to theta + phi.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

BLOCK = 8
GRID = 12
CENTER = (48.0, 48.0)

_JJ, _II = np.meshgrid(np.arange(GRID), np.arange(GRID))
BLOCK_X = BLOCK * _JJ + BLOCK / 2.0   # (12, 12) pixel x of block centres
BLOCK_Y = BLOCK * _II + BLOCK / 2.0   # (12, 12) pixel y of block centres


# --------------------------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class OrientationDB:
    """Stored orientation fields packed as matrices for vectorised Stage-1 scoring."""

    ids: list[str]
    paths: list[str]
    pattern_class: np.ndarray        # (N,) int, -1 = undetermined
    cos2w: np.ndarray                # (N, 144) cos(2 theta) * w
    sin2w: np.ndarray                # (N, 144) sin(2 theta) * w
    weight: np.ndarray               # (N, 144) reliability (0 = background)
    core: np.ndarray                 # (N, 2) core (x, y) in pixels, NaN = undetermined
    cluster_id: np.ndarray           # (N,) int, K-Means cluster of the print, -1 = not clustered

    @classmethod
    def from_global_docs(cls, docs: Sequence[dict[str, Any]]) -> "OrientationDB":
        theta, w, pc, core, cid = [], [], [], [], []
        for d in docs:
            t, wi = orientation_arrays(d["global_features"])
            theta.append(t)
            w.append(wi)
            p = d["global_features"].get("pattern_class")
            pc.append(-1 if p is None else int(p))
            c = (d["global_features"].get("singular_points") or {}).get("core")
            core.append([np.nan, np.nan] if c is None else [float(c[0]), float(c[1])])
            k = d.get("cluster_id")
            cid.append(-1 if k is None else int(k))
        th = np.asarray(theta, dtype=np.float64).reshape(len(docs), -1)
        wt = np.asarray(w, dtype=np.float64).reshape(len(docs), -1)
        return cls(
            ids=[d["id"] for d in docs],
            paths=[d.get("path") or f"{d['id']}.BMP" for d in docs],
            pattern_class=np.asarray(pc, dtype=np.int64),
            cos2w=(np.cos(2 * th) * wt).astype(np.float32),
            sin2w=(np.sin(2 * th) * wt).astype(np.float32),
            weight=wt.astype(np.float32),
            core=np.asarray(core, dtype=np.float64).reshape(len(docs), 2),
            cluster_id=np.asarray(cid, dtype=np.int64),
        )

    def subset(self, rows: np.ndarray) -> "OrientationDB":
        """The prints at `rows` only (used to search inside the probed clusters)."""
        rows = np.asarray(rows, dtype=np.int64)
        return OrientationDB(
            ids=[self.ids[i] for i in rows], paths=[self.paths[i] for i in rows],
            pattern_class=self.pattern_class[rows], cos2w=self.cos2w[rows], sin2w=self.sin2w[rows],
            weight=self.weight[rows], core=self.core[rows], cluster_id=self.cluster_id[rows],
        )

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(slots=True)
class Transform:
    phi: float   # degrees
    tx: float    # pixels
    ty: float    # pixels

    def as_list(self) -> list[float]:
        return [round(float(self.phi), 2), round(float(self.tx), 2), round(float(self.ty), 2)]


@dataclass(slots=True)
class LocalMatch:
    s_minu: float
    s_rc: float | None
    n_pairs: int
    n_query: int
    n_stored: int
    transform: Transform
    pairs: dict[int, int] = field(default_factory=dict)   # query minutia id -> stored id (1-based)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def orientation_arrays(global_features: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (theta_rad (12,12), weight (12,12)) where weight = reliability (0 on background blocks)."""
    theta = np.radians(np.asarray(global_features["orientation_field"], dtype=np.float64))
    rel_raw = global_features.get("orientation_reliability")
    if rel_raw is None:
        rel = np.ones((GRID, GRID), dtype=np.float64)
    else:
        rel_arr = np.asarray(rel_raw, dtype=np.float64)
        rel = rel_arr if rel_arr.shape == (GRID, GRID) else np.ones((GRID, GRID), dtype=np.float64)
    return theta, rel


def transform_points(xy: np.ndarray, phi_deg: float, tx: float, ty: float) -> np.ndarray:
    r = math.radians(phi_deg)
    c, s = math.cos(r), math.sin(r)
    x = xy[:, 0] - CENTER[0]
    y = xy[:, 1] - CENTER[1]
    return np.stack([c * x - s * y + CENTER[0] + tx, s * x + c * y + CENTER[1] + ty], axis=1)


def transform_grid(
    rot_range: float, rot_step: float, shift_range: float, shift_step: float
) -> list[Transform]:
    rots = np.arange(-rot_range, rot_range + 1e-9, rot_step)
    shifts = np.arange(-shift_range, shift_range + 1e-9, shift_step)
    return [Transform(float(p), float(x), float(y)) for p in rots for x in shifts for y in shifts]


# --------------------------------------------------------------------------------------------
# Stage 1: orientation-field search
# --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class OrientationSearchResult:
    score: np.ndarray            # (N,) best S in [-1, 1]  (-inf if overlap too small)
    transform_index: np.ndarray  # (N,) index into transforms
    overlap: np.ndarray          # (N,) overlap weight at the best transform / query weight


def orientation_search(
    q_theta: np.ndarray,
    q_weight: np.ndarray,
    db: OrientationDB,
    transforms: Sequence[Transform],
    min_overlap_ratio: float = 0.35,
) -> OrientationSearchResult:
    """Score every stored print against the query under every transform at once.

    For transform t, each valid query block k is moved to stored block g(k, t).  Building
    U_c[g, t] += w_q cos(2(theta_q + phi_t)) (and U_s, U_w likewise) turns the whole search into
    three matrix products  (N x 144) @ (144 x T).
    """
    mask = q_weight > 0
    qx, qy, qt, qw = BLOCK_X[mask], BLOCK_Y[mask], q_theta[mask], q_weight[mask]
    total = float(qw.sum())
    n_t = len(transforms)
    # All transforms at once (cost independent of N): move every valid query block centre under every
    # transform, find the stored block it lands on, and accumulate with one bincount per matrix.
    phi = np.radians(np.array([tr.phi for tr in transforms], dtype=np.float64))      # (T,)
    tx = np.array([tr.tx for tr in transforms], dtype=np.float64)
    ty = np.array([tr.ty for tr in transforms], dtype=np.float64)
    cphi, sphi = np.cos(phi), np.sin(phi)
    dx, dy = (qx - CENTER[0])[:, None], (qy - CENTER[1])[:, None]                       # (K, 1)
    mx = cphi * dx - sphi * dy + CENTER[0] + tx                                          # (K, T)
    my = sphi * dx + cphi * dy + CENTER[1] + ty
    jj = np.rint((mx - BLOCK / 2) / BLOCK).astype(np.int64)
    ii = np.rint((my - BLOCK / 2) / BLOCK).astype(np.int64)
    ok = (jj >= 0) & (jj < GRID) & (ii >= 0) & (ii < GRID)
    t_idx = np.broadcast_to(np.arange(n_t), ok.shape)
    flat = ((ii * GRID + jj) * n_t + t_idx)[ok]                                          # row-major (144, T)
    ang = (2.0 * (qt[:, None] + phi[None, :]))[ok]
    w_ok = np.broadcast_to(qw[:, None], ok.shape)[ok]
    size = GRID * GRID * n_t
    u_c = np.bincount(flat, weights=np.cos(ang) * w_ok, minlength=size).reshape(GRID * GRID, n_t).astype(np.float32)
    u_s = np.bincount(flat, weights=np.sin(ang) * w_ok, minlength=size).reshape(GRID * GRID, n_t).astype(np.float32)
    u_w = np.bincount(flat, weights=w_ok, minlength=size).reshape(GRID * GRID, n_t).astype(np.float32)

    num = db.cos2w @ u_c + db.sin2w @ u_s           # (N, T)  sum w_q w_d cos(2 dtheta)
    den = db.weight @ u_w                            # (N, T)  sum w_q w_d
    if total <= 0:
        neg = np.full(len(db), -np.inf)
        return OrientationSearchResult(neg, np.zeros(len(db), int), np.zeros(len(db)))
    score = np.where(den > min_overlap_ratio * total, num / np.maximum(den, 1e-9), -np.inf)
    best = score.argmax(axis=1)
    rows = np.arange(len(db))
    return OrientationSearchResult(
        score=score[rows, best],
        transform_index=best,
        overlap=den[rows, best] / total,
    )


# --------------------------------------------------------------------------------------------
# Stage 2: minutiae alignment, pairing, ridge counts
# --------------------------------------------------------------------------------------------
def _minutiae_array(local_features: dict[str, Any]) -> np.ndarray:
    return np.asarray(local_features.get("minutiae", []), dtype=np.float64).reshape(-1, 3)


def refine_alignment(
    mq: np.ndarray,
    md: np.ndarray,
    init: Transform,
    rot_window: float = 6.0,
    rot_step: float = 2.0,
    shift_window: float = 10.0,
    bin_px: float = 2.0,
    same_type: bool = True,
) -> tuple[int, Transform]:
    """Hough voting on translation for rotations near `init`; returns (votes, transform)."""
    best_votes, best = 0, init
    if len(mq) == 0 or len(md) == 0:
        return best_votes, best
    for phi in np.arange(init.phi - rot_window, init.phi + rot_window + 1e-9, rot_step):
        moved = transform_points(mq[:, :2], float(phi), 0.0, 0.0)
        dx = md[None, :, 0] - moved[:, None, 0]
        dy = md[None, :, 1] - moved[:, None, 1]
        ok = (np.abs(dx - init.tx) <= shift_window) & (np.abs(dy - init.ty) <= shift_window)
        if same_type:
            ok &= mq[:, None, 2] == md[None, :, 2]
        if not ok.any():
            continue
        bx = np.rint(dx[ok] / bin_px).astype(np.int64)
        by = np.rint(dy[ok] / bin_px).astype(np.int64)
        off = int(max(np.abs(bx).max(), np.abs(by).max())) + 2
        size = 2 * off + 1
        acc = np.zeros((size, size), np.int32)
        np.add.at(acc, (by + off, bx + off), 1)
        # 3x3 box sum: votes falling into neighbouring bins support the same translation
        pad = np.pad(acc, 1)
        smooth = sum(pad[1 + a : 1 + a + size, 1 + b : 1 + b + size] for a in (-1, 0, 1) for b in (-1, 0, 1))
        iy, ix = np.unravel_index(int(smooth.argmax()), smooth.shape)
        votes = int(smooth[iy, ix])
        if votes > best_votes:
            best_votes = votes
            best = Transform(float(phi), float((ix - off) * bin_px), float((iy - off) * bin_px))
    return best_votes, best


def pair_minutiae(
    mq: np.ndarray, md: np.ndarray, tr: Transform, radius: float = 6.0, same_type: bool = True
) -> dict[int, int]:
    """Greedy one-to-one pairing (closest first). Returns {query_id: stored_id}, ids 1-based."""
    if len(mq) == 0 or len(md) == 0:
        return {}
    moved = transform_points(mq[:, :2], tr.phi, tr.tx, tr.ty)
    tree = cKDTree(md[:, :2])
    cand: list[tuple[float, int, int]] = []
    for i, nbrs in enumerate(tree.query_ball_point(moved, radius)):
        for j in nbrs:
            if same_type and md[j, 2] != mq[i, 2]:
                continue
            cand.append((float(np.hypot(*(md[j, :2] - moved[i]))), i, j))
    cand.sort()
    used_q: set[int] = set()
    used_d: set[int] = set()
    pairs: dict[int, int] = {}
    for _, i, j in cand:
        if i in used_q or j in used_d:
            continue
        used_q.add(i)
        used_d.add(j)
        pairs[i + 1] = j + 1
    return pairs


def triangle_shape_score(q_tri: Sequence[Sequence[float]], d_tri: Sequence[Sequence[float]],
                         side_tol: float = 2.0) -> float | None:
    """S_tri = (triangles of q with a same-shape triangle in d + triangles of d with one in q) / (n_q + n_d).

    Two triangles have the same shape when their vertex types (t1, t2, t3) are equal and each of the
    sorted sides d1 <= d2 <= d3 differs by at most `side_tol` px (the angles follow from the sides).
    The 9-number vector is invariant to rotation and shift, so no alignment is needed.
    """
    q = np.unique(np.round(np.asarray(q_tri, dtype=np.float64).reshape(-1, 9), 3), axis=0)
    d = np.unique(np.round(np.asarray(d_tri, dtype=np.float64).reshape(-1, 9), 3), axis=0)
    if len(q) == 0 or len(d) == 0:
        return None
    same_sides = np.abs(q[:, None, :3] - d[None, :, :3]).max(axis=2) <= side_tol + 1e-9   # (n_q, n_d)
    same = same_sides & (q[:, None, 6:9] == d[None, :, 6:9]).all(axis=2)
    # symmetric share in [0, 1]: triangles of q found in d plus triangles of d found in q
    return float(same.any(axis=1).sum() + same.any(axis=0).sum()) / (len(q) + len(d))


def rank_fusion(components: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Rank voting (Borda count) where a feature votes only if it is determined ("có thì xét").

    components[f][j] = similarity of candidate j for feature f (higher = more similar),
    NaN = undetermined for this pair (missing in the query or in the candidate).
    For each feature, the n_f candidates where it is determined are ranked (1 = most similar, ties
    share the mean rank) and get the vote  p = (n_f - rank) / (n_f - 1)  in [0, 1]  (1 = best);
    undetermined -> no vote (not evidence of difference, report 2.3). A feature determined for fewer
    than 2 candidates cannot rank anything and gives no vote.
    Returns (vote per feature, score = mean of the votes present, number of votes).
    No weights: every determined feature has one vote and the scales of the similarities do not matter.
    """
    votes: dict[str, np.ndarray] = {}
    for k, v in components.items():
        v = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(v)
        n_f = int(ok.sum())
        p = np.full(len(v), np.nan)
        if n_f >= 2:
            p[ok] = (n_f - rankdata(-v[ok], method="average")) / (n_f - 1)
        votes[k] = p
    mat = np.vstack(list(votes.values()))
    count = np.isfinite(mat).sum(axis=0)
    score = np.where(count > 0, np.nansum(mat, axis=0) / np.maximum(count, 1), 0.0)
    return votes, score, count


def ridge_count_score(q_rc: Sequence[Sequence[Any]], d_rc: Sequence[Sequence[Any]],
                      pairs: dict[int, int], tolerance: int = 1) -> float | None:
    """Share of the query's neighbour pairs whose ridge count is confirmed in the stored print.

    Normalised by ALL query pairs (not only the compared ones) so a print with few paired
    minutiae cannot reach a high score from a handful of lucky agreements.
    """
    stored: dict[tuple[int, int], int] = {}
    for i, j, n in d_rc:
        if n is not None:
            stored[(int(i), int(j))] = int(n)
            stored.setdefault((int(j), int(i)), int(n))
    seen: set[tuple[int, int]] = set()
    total = agree = 0
    for i, j, n in q_rc:
        if n is None or (j, i) in seen:
            continue
        seen.add((i, j))
        total += 1
        if i in pairs and j in pairs:
            m = stored.get((pairs[i], pairs[j]))
            if m is not None and abs(m - int(n)) <= tolerance:
                agree += 1
    return agree / total if total else None


def match_local(
    q_local: dict[str, Any],
    d_local: dict[str, Any],
    init: Transform,
    *,
    rot_window: float = 6.0,
    rot_step: float = 2.0,
    shift_window: float = 10.0,
    bin_px: float = 2.0,
    pair_radius: float = 6.0,
    same_type: bool = True,
) -> LocalMatch:
    mq = _minutiae_array(q_local)
    md = _minutiae_array(d_local)
    _, tr = refine_alignment(mq, md, init, rot_window, rot_step, shift_window, bin_px, same_type)
    pairs = pair_minutiae(mq, md, tr, pair_radius, same_type)
    n = len(pairs)
    s_minu = n * n / (len(mq) * len(md)) if len(mq) and len(md) else 0.0
    return LocalMatch(
        s_minu=s_minu,
        s_rc=ridge_count_score(q_local.get("ridge_counts", []), d_local.get("ridge_counts", []), pairs),
        n_pairs=n,
        n_query=len(mq),
        n_stored=len(md),
        transform=tr,
        pairs=pairs,
    )


# --------------------------------------------------------------------------------------------
# Global (visual) similarity components – vectorised over all N stored prints
# --------------------------------------------------------------------------------------------
def orientation_similarity(raw: np.ndarray, floor: float = 0.5) -> np.ndarray:
    """Map the weighted mean cos(2*dtheta) in [-1, 1] to [0, 1].

    `floor` is the agreement treated as "no similarity": mean cos(2*dtheta) = 0.5 is a mean angle
    gap of ~30 deg. Prints whose overlap was too small (-inf) get 0.
    """
    out = np.clip((raw - floor) / (1.0 - floor), 0.0, 1.0)
    return np.where(np.isfinite(raw), out, 0.0)


def class_similarity(q_class: int | None, db_class: np.ndarray) -> np.ndarray:
    """S_class: 1 same pattern class, 0 different, NaN if either is undetermined (2.1c)."""
    if q_class is None:
        return np.full(len(db_class), np.nan)
    return np.where(db_class < 0, np.nan, (db_class == int(q_class)).astype(np.float64))


def core_similarity(q_core: Sequence[float] | None, db_core: np.ndarray, sigma_px: float) -> np.ndarray:
    """S_core = exp(-d^2 / (2 sigma^2)), d = distance between the two cores in pixels (2.1b).

    NaN if either core is undetermined (report 2.3: undetermined is not evidence of difference).
    """
    if q_core is None:
        return np.full(len(db_core), np.nan)
    d = np.hypot(db_core[:, 0] - float(q_core[0]), db_core[:, 1] - float(q_core[1]))
    return np.exp(-0.5 * (d / sigma_px) ** 2)


def fuse_arrays(components: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Vectorised `fuse`: per row weighted mean of the finite components (NaN is skipped)."""
    n = len(components[0])
    num = np.zeros(n)
    den = np.zeros(n)
    for comp, w in zip(components, weights):
        if w <= 0:
            continue
        ok = np.isfinite(comp)
        num[ok] += w * comp[ok]
        den[ok] += w
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


# --------------------------------------------------------------------------------------------
# Local score & final combination
# --------------------------------------------------------------------------------------------
def local_score(m: LocalMatch, weights: Sequence[float] = (0.5, 0.3)) -> float:
    """S_local = w1*S_minu + w2*S_rc (2.2a, 2.2c); a missing S_rc counts as 0."""
    w_minu, w_rc = weights
    return w_minu * m.s_minu + w_rc * (m.s_rc or 0.0)


def combine_scores(s_global: float, s_local: float | None, local_weight: float = 0.2) -> float:
    """S = (1 - w) * S_global + w * S_local (report 2.3: global groups, local separates prints whose
    global structure is nearly identical). Without local features S = S_global."""
    if s_local is None:
        return float(s_global)
    return (1.0 - local_weight) * float(s_global) + local_weight * float(s_local)


# --------------------------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------------------------
def fuse(components: Sequence[float | None], weights: Sequence[float]) -> float:
    """Weighted mean of the available components; None (undetermined) is skipped and the
    remaining weights are renormalised (report 2.3: undetermined is not evidence of difference)."""
    parts = [(w, s) for w, s in zip(weights, components) if s is not None and w > 0]
    if not parts:
        return 0.0
    return sum(w * s for w, s in parts) / sum(w for w, _ in parts)
