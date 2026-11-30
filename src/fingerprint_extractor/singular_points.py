"""Section 2.1.b: Singular point detection (Core and Delta) via Poincaré Index."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ExtractionConfig
from .models import SingularPoint, SingularPointsResult
from .orientation import OrientationFieldData

# 8-neighbor clockwise offsets around (i, j)
_CW_OFFSETS_R1: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
)

# 16-neighbor clockwise perimeter offsets at radius R=2 around (i, j) (for Whorl check in Section 2.1.c)
_CW_OFFSETS_R2: tuple[tuple[int, int], ...] = (
    (-2, -2),
    (-2, -1),
    (-2, 0),
    (-2, 1),
    (-2, 2),
    (-1, 2),
    (0, 2),
    (1, 2),
    (2, 2),
    (2, 1),
    (2, 0),
    (2, -1),
    (2, -2),
    (1, -2),
    (0, -2),
    (-1, -2),
)


@dataclass(slots=True)
class SingularPointsData:
    """Detected singularities plus R=2 loop integrals for whorl confirmation."""

    result: SingularPointsResult
    core_r2_indices: list[float]


def _wrap_angle_diff(delta: float) -> float:
    """Wrap orientation difference into [-pi/2, pi/2) per Section 2.1.b Step 2."""
    half_pi = math.pi / 2.0
    if delta >= half_pi:
        return delta - math.pi
    if delta < -half_pi:
        return delta + math.pi
    return delta


def compute_poincare_at_ring(
    angles_rad: np.ndarray,
    valid_mask: np.ndarray,
    i: int,
    j: int,
    offsets: tuple[tuple[int, int], ...],
    require_all_valid: bool = True,
) -> float | None:
    """Compute Poincaré index around block (i, j) along an ordered closed loop of offsets."""
    rows, cols = angles_rad.shape
    ring_angles: list[float] = []
    valid_count = 0

    for di, dj in offsets:
        ni, nj = i + di, j + dj
        if not (0 <= ni < rows and 0 <= nj < cols):
            return None
        if valid_mask[ni, nj]:
            valid_count += 1
        elif require_all_valid:
            return None
        ring_angles.append(float(angles_rad[ni, nj]))

    if not require_all_valid and valid_count < len(offsets) * 0.75:
        return None

    total = 0.0
    n = len(ring_angles)
    for k in range(n):
        diff = ring_angles[(k + 1) % n] - ring_angles[k]
        total += _wrap_angle_diff(diff)

    return total / (2.0 * math.pi)


def _cluster_candidates(
    candidates: list[SingularPoint],
    merge_dist_blocks: float,
    bs: int,
) -> list[SingularPoint]:
    """Merge tight adjacent same-sign singular blocks into clean representative points."""
    if not candidates:
        return []

    used = [False] * len(candidates)
    clustered: list[SingularPoint] = []

    for idx, seed in enumerate(candidates):
        if used[idx]:
            continue
        group = [seed]
        used[idx] = True
        changed = True
        while changed:
            changed = False
            for jdx, cand in enumerate(candidates):
                if used[jdx]:
                    continue
                if any(
                    math.hypot(cand.block_row - g.block_row, cand.block_col - g.block_col)
                    <= merge_dist_blocks
                    for g in group
                ):
                    group.append(cand)
                    used[jdx] = True
                    changed = True

        avg_r = float(np.mean([g.block_row for g in group]))
        avg_c = float(np.mean([g.block_col for g in group]))
        best_row = int(math.floor(avg_r + 0.5))
        best_col = int(math.floor(avg_c + 0.5))

        # Keep the highest magnitude Poincaré value (never falsely sum adjacent 0.5 + 0.5 -> 1.0;
        # true +1.0 whorls are verified via R=1 == +1 or the R=2 outer loop test in Section 2.1.c).
        pi_val = max((g.poincare_index for g in group), key=lambda v: abs(v))

        clustered.append(
            SingularPoint(
                x=bs * best_col + bs // 2,
                y=bs * best_row + bs // 2,
                block_row=best_row,
                block_col=best_col,
                poincare_index=round(float(pi_val), 4),
            )
        )

    return clustered


def detect_singular_points(
    orientation: OrientationFieldData,
    config: ExtractionConfig | None = None,
) -> SingularPointsData:
    """Detect Core (+1/2 or +1) and Delta (-1/2) points from the 12x12 orientation matrix."""
    cfg = config or ExtractionConfig()
    angles = orientation.angles_rad
    valid = orientation.valid_mask
    rows, cols = angles.shape
    bs = cfg.block_size
    tol = cfg.poincare_tolerance

    core_candidates: list[SingularPoint] = []
    delta_candidates: list[SingularPoint] = []

    margin = max(1, cfg.core_border_margin_blocks)
    for i in range(margin, rows - margin):
        for j in range(margin, cols - margin):
            if not valid[i, j]:
                continue
            p_val = compute_poincare_at_ring(angles, valid, i, j, _CW_OFFSETS_R1, require_all_valid=True)
            if p_val is None:
                continue

            px = bs * j + bs // 2
            py = bs * i + bs // 2

            if abs(p_val - 1.0) <= tol:
                core_candidates.append(
                    SingularPoint(x=px, y=py, block_row=i, block_col=j, poincare_index=1.0)
                )
            elif abs(p_val - 0.5) <= tol:
                core_candidates.append(
                    SingularPoint(x=px, y=py, block_row=i, block_col=j, poincare_index=0.5)
                )
            elif abs(p_val + 0.5) <= tol:
                delta_candidates.append(
                    SingularPoint(x=px, y=py, block_row=i, block_col=j, poincare_index=-0.5)
                )

    cores = _cluster_candidates(
        core_candidates,
        merge_dist_blocks=cfg.singular_merge_distance_blocks,
        bs=bs,
    )
    deltas = _cluster_candidates(
        delta_candidates,
        merge_dist_blocks=cfg.singular_merge_distance_blocks,
        bs=bs,
    )

    # Sort cores by closeness to fingerprint center (favoring central core over peripheral noise)
    if np.any(valid):
        ys, xs = np.nonzero(valid)
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
    else:
        cy, cx = rows / 2.0, cols / 2.0

    cores.sort(key=lambda sp: (-(abs(sp.poincare_index)), math.hypot(sp.block_row - cy, sp.block_col - cx)))
    # Deltas usually appear in lower/outer sides below core
    deltas.sort(key=lambda sp: (-sp.block_row, math.hypot(sp.block_row - cy, sp.block_col - cx)))

    # Compute R=2 loop Poincaré index around each clustered core (Section 2.1.c whorl test)
    core_r2_indices: list[float] = []
    for c in cores:
        r2_val = compute_poincare_at_ring(
            angles,
            valid,
            c.block_row,
            c.block_col,
            _CW_OFFSETS_R2,
            require_all_valid=False,
        )
        if r2_val is None:
            core_r2_indices.append(c.poincare_index)
        else:
            core_r2_indices.append(round(float(r2_val), 4))

    primary_core = cores[0] if cores else None
    primary_delta = deltas[0] if deltas else None

    result = SingularPointsResult(
        core=primary_core,
        delta=primary_delta,
        cores=cores,
        deltas=deltas,
        core_status="determined" if primary_core is not None else "undetermined",
        delta_status="determined" if primary_delta is not None else "undetermined",
    )
    return SingularPointsData(result=result, core_r2_indices=core_r2_indices)
