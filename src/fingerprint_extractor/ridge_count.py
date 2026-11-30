"""Section 2.2.c: Inter-minutia Ridge Count extraction."""

from __future__ import annotations

import numpy as np

from .config import ExtractionConfig
from .models import MinutiaPoint, RidgeCountEntry, RidgeCountsResult
from .preprocessing import PreprocessedImage


def count_ridges_between(
    m_i: MinutiaPoint,
    m_j: MinutiaPoint,
    skeleton: np.ndarray,
    roi_mask: np.ndarray,
    min_valid_ratio: float,
) -> tuple[int | None, str]:
    """Count ridge crossings along sampled line segment between M_i and M_j (Section 2.2.c).

    Returns (ridge_count, status). If the connecting path leaves the valid foreground ROI
    excessively, returns (None, "undetermined").
    """
    h, w = skeleton.shape
    dx = m_j.x - m_i.x
    dy = m_j.y - m_i.y
    n_steps = max(abs(dx), abs(dy))
    if n_steps == 0:
        return 0, "determined"

    ks = np.arange(n_steps + 1, dtype=np.float64)
    xs = np.clip(np.round(m_i.x + ks * (dx / n_steps)).astype(int), 0, w - 1)
    ys = np.clip(np.round(m_i.y + ks * (dy / n_steps)).astype(int), 0, h - 1)

    valid_ratio = float(np.mean(roi_mask[ys, xs]))
    if valid_ratio < min_valid_ratio:
        return None, "undetermined"

    seq = skeleton[ys, xs]
    transitions = int(np.sum((seq[:-1] == 0) & (seq[1:] == 1)))
    return transitions, "determined"


def extract_ridge_counts(
    minutiae: list[MinutiaPoint],
    skeleton: np.ndarray,
    preprocessed: PreprocessedImage,
    config: ExtractionConfig | None = None,
) -> RidgeCountsResult:
    """Compute ridge counts between neighboring minutiae pairs (i, j)."""
    cfg = config or ExtractionConfig()
    n = len(minutiae)
    if n < 2:
        return RidgeCountsResult(
            mode=cfg.ridge_count_mode,
            k_neighbors=cfg.ridge_count_k,
            count=0,
            items=[],
        )

    coords = np.array([(m.x, m.y) for m in minutiae], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])

    items: list[RidgeCountEntry] = []
    k = min(cfg.ridge_count_k, n - 1)

    for i, m_i in enumerate(minutiae):
        if cfg.ridge_count_mode == "all":
            neighbor_indices = [j for j in range(n) if j != i]
        else:
            candidates = [(float(dist_mat[i, j]), j) for j in range(n) if j != i]
            candidates.sort(key=lambda item: (item[0], minutiae[item[1]].id))
            neighbor_indices = [j for _, j in candidates[:k]]

        for j in neighbor_indices:
            m_j = minutiae[j]
            rc_val, status = count_ridges_between(
                m_i,
                m_j,
                skeleton,
                preprocessed.roi_mask,
                cfg.ridge_count_min_valid_ratio,
            )
            items.append(
                RidgeCountEntry(
                    from_id=m_i.id,
                    to_id=m_j.id,
                    ridge_count=rc_val,
                    status=status,
                )
            )

    return RidgeCountsResult(
        mode=cfg.ridge_count_mode,
        k_neighbors=k if cfg.ridge_count_mode == "knn" else n - 1,
        count=len(items),
        items=items,
    )
