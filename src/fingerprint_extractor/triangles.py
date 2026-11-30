"""Section 2.2.b: Local k-NN (k=2) geometric minutiae triangle configurations."""

from __future__ import annotations

import math

import numpy as np

from .config import ExtractionConfig
from .models import MinutiaPoint, MinutiaTriangle, TrianglesResult


def _triangle_area(a: MinutiaPoint, b: MinutiaPoint, c: MinutiaPoint) -> float:
    return 0.5 * abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))


def _law_of_cosines_deg(adj1: float, adj2: float, opp: float) -> float:
    denom = 2.0 * adj1 * adj2
    if denom <= 1e-12:
        return 0.0
    cos_val = (adj1 * adj1 + adj2 * adj2 - opp * opp) / denom
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def extract_knn_triangles(
    minutiae: list[MinutiaPoint],
    config: ExtractionConfig | None = None,
) -> TrianglesResult:
    """Build normalized 9-component k-NN (k=2) triangle descriptors for all minutiae.

    For each minutia M_i:
    1. Find its k=2 nearest non-collinear minutiae M_{i,1}, M_{i,2}.
    2. Compute side lengths and interior angles via Law of Cosines.
    3. Sort sides ascending (d1 <= d2 <= d3) and align opposite angles (alpha1, alpha2, alpha3)
       and vertex types (t1, t2, t3) opposite each corresponding edge.
    """
    cfg = config or ExtractionConfig()
    k = cfg.triangle_k
    n = len(minutiae)
    if n < 3 or k != 2:
        return TrianglesResult(k=k, count=0, items=[])

    coords = np.array([(m.x, m.y) for m in minutiae], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])

    items: list[MinutiaTriangle] = []

    for i, anchor in enumerate(minutiae):
        # Sort candidate indices by ascending distance, tie-breaking by minutia ID
        candidates = [
            (float(dist_mat[i, j]), j)
            for j in range(n)
            if j != i
        ]
        candidates.sort(key=lambda item: (item[0], minutiae[item[1]].id))

        # Select 2 nearest neighbors forming a non-collinear triangle
        chosen_pair: tuple[MinutiaPoint, MinutiaPoint] | None = None
        first_idx = candidates[0][1]
        m1 = minutiae[first_idx]
        for _, second_idx in candidates[1:]:
            m2 = minutiae[second_idx]
            if _triangle_area(anchor, m1, m2) >= cfg.min_triangle_area_px2:
                chosen_pair = (m1, m2)
                break

        # Fallback scan if anchor and nearest neighbor were collinear with others
        if chosen_pair is None:
            for pos_a in range(len(candidates)):
                va = minutiae[candidates[pos_a][1]]
                for pos_b in range(pos_a + 1, len(candidates)):
                    vb = minutiae[candidates[pos_b][1]]
                    if _triangle_area(anchor, va, vb) >= cfg.min_triangle_area_px2:
                        chosen_pair = (va, vb)
                        break
                if chosen_pair is not None:
                    break

        if chosen_pair is None:
            continue

        m_n1, m_n2 = chosen_pair

        # Vertices (v0=anchor, v1=m_n1, v2=m_n2) with their OPPOSITE edge lengths:
        # side opposite anchor = d(m_n1, m_n2)
        # side opposite m_n1   = d(anchor, m_n2)
        # side opposite m_n2   = d(anchor, m_n1)
        side_opp_anchor = math.hypot(m_n2.x - m_n1.x, m_n2.y - m_n1.y)
        side_opp_n1 = math.hypot(m_n2.x - anchor.x, m_n2.y - anchor.y)
        side_opp_n2 = math.hypot(m_n1.x - anchor.x, m_n1.y - anchor.y)

        ang_anchor = _law_of_cosines_deg(side_opp_n2, side_opp_n1, side_opp_anchor)
        ang_n1 = _law_of_cosines_deg(side_opp_n2, side_opp_anchor, side_opp_n1)
        ang_n2 = 180.0 - (ang_anchor + ang_n1)

        # Pair each side length with its opposite vertex angle, type, and ID, then sort d1 <= d2 <= d3
        records = [
            (side_opp_anchor, ang_anchor, anchor.type, anchor.id),
            (side_opp_n1, ang_n1, m_n1.type, m_n1.id),
            (side_opp_n2, ang_n2, m_n2.type, m_n2.id),
        ]
        records.sort(key=lambda r: (r[0], r[3]))

        sides = [round(r[0], 4) for r in records]
        angles = [round(r[1], 4) for r in records]
        types = [int(r[2]) for r in records]
        point_ids = [int(r[3]) for r in records]
        vector_9: list[float | int] = [*sides, *angles, *types]

        items.append(
            MinutiaTriangle(
                anchor_id=anchor.id,
                point_ids=point_ids,
                sides_px=sides,
                angles_deg=angles,
                types=types,
                vector_9=vector_9,
            )
        )

    return TrianglesResult(k=k, count=len(items), items=items)
