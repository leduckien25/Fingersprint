"""Section 2.2.a: Zhang-Suen ridge thinning and Crossing Number minutiae extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ExtractionConfig
from .models import MinutiaPoint, MinutiaeResult
from .preprocessing import PreprocessedImage


@dataclass(slots=True)
class MinutiaeData:
    """Skeleton matrix plus extracted minutiae structures."""

    skeleton: np.ndarray  # uint8 (H, W) in {0, 1}
    result: MinutiaeResult


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """Thin a binary ridge matrix (1=ridge, 0=background) to 1px width using Zhang-Suen."""
    skel = (binary > 0).astype(np.uint8)
    if not np.any(skel):
        return skel

    padded = np.pad(skel, pad_width=1, mode="constant", constant_values=0)

    while True:
        changed = False

        # Sub-iteration 1
        p1 = padded[1:-1, 1:-1]
        p2 = padded[0:-2, 1:-1]
        p3 = padded[0:-2, 2:]
        p4 = padded[1:-1, 2:]
        p5 = padded[2:, 2:]
        p6 = padded[2:, 1:-1]
        p7 = padded[2:, 0:-2]
        p8 = padded[1:-1, 0:-2]
        p9 = padded[0:-2, 0:-2]

        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )
        m1 = (
            (p1 == 1)
            & (b >= 2)
            & (b <= 6)
            & (a == 1)
            & ((p2 * p4 * p6) == 0)
            & ((p4 * p6 * p8) == 0)
        )
        if np.any(m1):
            padded[1:-1, 1:-1][m1] = 0
            changed = True

        # Sub-iteration 2 (re-evaluate neighbors on updated skeleton)
        p1 = padded[1:-1, 1:-1]
        p2 = padded[0:-2, 1:-1]
        p3 = padded[0:-2, 2:]
        p4 = padded[1:-1, 2:]
        p5 = padded[2:, 2:]
        p6 = padded[2:, 1:-1]
        p7 = padded[2:, 0:-2]
        p8 = padded[1:-1, 0:-2]
        p9 = padded[0:-2, 0:-2]

        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )
        m2 = (
            (p1 == 1)
            & (b >= 2)
            & (b <= 6)
            & (a == 1)
            & ((p2 * p4 * p8) == 0)
            & ((p2 * p6 * p8) == 0)
        )
        if np.any(m2):
            padded[1:-1, 1:-1][m2] = 0
            changed = True

        if not changed:
            break

    return padded[1:-1, 1:-1].copy()


def _compute_crossing_number(skeleton: np.ndarray) -> np.ndarray:
    """Compute Crossing Number CN(P0) = 0.5 * sum |P_k - P_{k+1}| for all pixels."""
    p = np.pad(skeleton.astype(np.int16), pad_width=1, mode="constant", constant_values=0)
    ring = [
        p[0:-2, 1:-1],  # N
        p[0:-2, 2:],    # NE
        p[1:-1, 2:],    # E
        p[2:, 2:],      # SE
        p[2:, 1:-1],    # S
        p[2:, 0:-2],    # SW
        p[1:-1, 0:-2],  # W
        p[0:-2, 0:-2],  # NW
    ]
    cn = np.zeros(skeleton.shape, dtype=np.int16)
    for k in range(8):
        cn += np.abs(ring[k] - ring[(k + 1) % 8])
    cn //= 2
    return np.where(skeleton > 0, cn, 0)


def _prune_short_spurs(skeleton: np.ndarray, max_spur_len: int) -> np.ndarray:
    """Remove tiny terminal spurs of length <= max_spur_len connected to junctions."""
    if max_spur_len <= 0 or not np.any(skeleton):
        return skeleton

    skel = skeleton.copy()
    h, w = skel.shape
    offsets = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))

    cn = _compute_crossing_number(skel)
    end_ys, end_xs = np.nonzero((skel == 1) & (cn == 1))

    for sy, sx in zip(end_ys.tolist(), end_xs.tolist()):
        if skel[sy, sx] == 0:
            continue
        path = [(sy, sx)]
        cy, cx = sy, sx
        prev: tuple[int, int] | None = None
        hit_junction = False

        for _ in range(max_spur_len):
            nbrs = []
            for dy, dx in offsets:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] == 1 and (ny, nx) != prev:
                    nbrs.append((ny, nx))
            if len(nbrs) != 1:
                if len(nbrs) >= 2:
                    hit_junction = True
                break
            ny, nx = nbrs[0]
            # Check degree of next pixel in skeleton
            deg = 0
            for dy, dx in offsets:
                yy, xx = ny + dy, nx + dx
                if 0 <= yy < h and 0 <= xx < w and skel[yy, xx] == 1:
                    deg += 1
            if deg >= 3:
                hit_junction = True
                break
            path.append((ny, nx))
            prev = (cy, cx)
            cy, cx = ny, nx

        if hit_junction and len(path) <= max_spur_len:
            for py, px in path:
                skel[py, px] = 0

    return skel


def _deduplicate_minutiae(
    raw_points: list[tuple[int, int, int]],
    min_distance_px: float,
) -> list[tuple[int, int, int]]:
    """Collapse cluster of identical-type minutiae or ultra-close ridge breaks."""
    if not raw_points or min_distance_px <= 0:
        return raw_points

    # First merge adjacent pixels of the same type (e.g., 2x2 staircase at a bifurcation).
    kept: list[tuple[int, int, int]] = []
    used = [False] * len(raw_points)

    for i, (xi, yi, ti) in enumerate(raw_points):
        if used[i]:
            continue
        cluster = [(xi, yi, ti)]
        used[i] = True
        for j in range(i + 1, len(raw_points)):
            if used[j]:
                continue
            xj, yj, tj = raw_points[j]
            if tj == ti and math.hypot(xj - xi, yj - yi) <= min_distance_px:
                cluster.append((xj, yj, tj))
                used[j] = True
        # Pick representative pixel nearest centroid from original skeleton points
        cx = sum(p[0] for p in cluster) / len(cluster)
        cy = sum(p[1] for p in cluster) / len(cluster)
        rep = min(cluster, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        kept.append(rep)

    return kept


def extract_minutiae(
    binary_ridges: np.ndarray,
    preprocessed: PreprocessedImage,
    config: ExtractionConfig | None = None,
) -> MinutiaeData:
    """Thin binary ridges with Zhang-Suen and detect Endings (CN=1) and Bifurcations (CN=3)."""
    cfg = config or ExtractionConfig()
    skeleton = zhang_suen_thinning(binary_ridges)
    skeleton = _prune_short_spurs(skeleton, cfg.spur_prune_length_px)

    cn = _compute_crossing_number(skeleton)
    interior = preprocessed.roi_interior_mask

    raw_points: list[tuple[int, int, int]] = []
    ys, xs = np.nonzero((skeleton == 1) & interior & ((cn == 1) | (cn == 3)))
    for y, x in zip(ys.tolist(), xs.tolist()):
        t_val = 0 if int(cn[y, x]) == 1 else 1
        raw_points.append((int(x), int(y), t_val))

    raw_points.sort(key=lambda pt: (pt[1], pt[0], pt[2]))
    filtered = _deduplicate_minutiae(raw_points, cfg.min_minutia_pair_distance_px)
    filtered.sort(key=lambda pt: (pt[1], pt[0], pt[2]))

    points = [
        MinutiaPoint(
            id=idx + 1,
            x=x,
            y=y,
            type=t_val,
            type_name="ending" if t_val == 0 else "bifurcation",
        )
        for idx, (x, y, t_val) in enumerate(filtered)
    ]

    ending_count = sum(1 for p in points if p.type == 0)
    bif_count = len(points) - ending_count

    return MinutiaeData(
        skeleton=skeleton,
        result=MinutiaeResult(
            count=len(points),
            ending_count=ending_count,
            bifurcation_count=bif_count,
            points=points,
        ),
    )
