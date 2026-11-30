"""Section 2.1.a: Orientation Field estimation via Sobel gradients and Double-Angle averaging."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import ExtractionConfig
from .models import OrientationFieldResult
from .preprocessing import PreprocessedImage

_SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
_SOBEL_Y = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64)


@dataclass(slots=True)
class OrientationFieldData:
    """Internal orientation field arrays plus serialized result structure."""

    angles_rad: np.ndarray  # float64 (m, n) in [0, pi)
    angles_deg: np.ndarray  # float64 (m, n) in [0, 180)
    reliability: np.ndarray  # float64 (m, n) in [0, 1]
    valid_mask: np.ndarray  # bool (m, n)
    vx_raw: np.ndarray
    vy_raw: np.ndarray
    result: OrientationFieldResult


def compute_orientation_field(
    preprocessed: PreprocessedImage,
    config: ExtractionConfig | None = None,
) -> OrientationFieldData:
    """Compute the block-wise ridge orientation field according to Section 2.1.a.

    Steps:
    1. Divide image (M x N = 103 x 96) into non-overlapping W x W (8 x 8) blocks -> m x n (12 x 12).
    2. Convolve clean grayscale image with 3x3 Sobel masks S_x and S_y.
    3. Accumulate doubled-angle vectors Vx = sum(2*Gx*Gy), Vy = sum(Gx^2 - Gy^2) per block.
    4. Compute reliability (coherence) and valid foreground mask, optionally smooth (Vx, Vy),
       and recover tangent angle theta = (0.5 * atan2(Vx, Vy) + pi/2) mod pi.
    """
    cfg = config or ExtractionConfig()
    img_f = preprocessed.clean_gray.astype(np.float64)
    bs = cfg.block_size
    h, w = img_f.shape
    rows = h // bs
    cols = w // bs

    # Convolution (flip kernel for filter2D correlation -> exact mathematical convolution S (*) I)
    gx = cv2.filter2D(img_f, cv2.CV_64F, np.flip(_SOBEL_X), borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(img_f, cv2.CV_64F, np.flip(_SOBEL_Y), borderType=cv2.BORDER_REFLECT)

    vx = np.zeros((rows, cols), dtype=np.float64)
    vy = np.zeros((rows, cols), dtype=np.float64)
    energy = np.zeros((rows, cols), dtype=np.float64)
    reliability = np.zeros((rows, cols), dtype=np.float64)
    valid_mask = np.zeros((rows, cols), dtype=bool)

    for i in range(rows):
        u0, u1 = i * bs, (i + 1) * bs
        for j in range(cols):
            v0, v1 = j * bs, (j + 1) * bs
            frame_patch = preprocessed.valid_frame_mask[u0:u1, v0:v1]
            roi_patch = preprocessed.roi_mask[u0:u1, v0:v1]
            if not np.any(frame_patch):
                continue

            # Ignore pixels inside synthetic frame border if a block overlaps it (e.g. col j=11)
            weight = frame_patch.astype(np.float64)
            gx_p = gx[u0:u1, v0:v1] * weight
            gy_p = gy[u0:u1, v0:v1] * weight

            vx_ij = float(np.sum(2.0 * gx_p * gy_p))
            vy_ij = float(np.sum(gx_p * gx_p - gy_p * gy_p))
            e_ij = float(np.sum(gx_p * gx_p + gy_p * gy_p))

            vx[i, j] = vx_ij
            vy[i, j] = vy_ij
            energy[i, j] = e_ij

            coh = math.hypot(vx_ij, vy_ij) / (e_ij + 1e-9)
            reliability[i, j] = float(np.clip(coh, 0.0, 1.0))

            valid_count = max(1, int(np.sum(frame_patch)))
            roi_cov = float(np.sum(roi_patch)) / valid_count
            if roi_cov >= 0.30 and e_ij > cfg.min_gradient_energy:
                valid_mask[i, j] = True

    if cfg.smooth_orientation and np.any(valid_mask):
        # Normalized convolution over valid foreground blocks so background zeros do not bias edges.
        mask_f = valid_mask.astype(np.float64)
        # Normalize each block vector before smoothing so strong high-contrast patches don't overpower faint valid ridges.
        mag = np.hypot(vx, vy)
        vx_unit = np.where(mag > 1e-9, vx / (mag + 1e-9), 0.0) * mask_f
        vy_unit = np.where(mag > 1e-9, vy / (mag + 1e-9), 0.0) * mask_f

        sigma = cfg.orientation_smooth_sigma
        w_sum = gaussian_filter(mask_f, sigma=sigma, mode="nearest")
        vx_s = gaussian_filter(vx_unit, sigma=sigma, mode="nearest")
        vy_s = gaussian_filter(vy_unit, sigma=sigma, mode="nearest")

        vx_use = np.where(w_sum > 1e-6, vx_s / (w_sum + 1e-9), vx)
        vy_use = np.where(w_sum > 1e-6, vy_s / (w_sum + 1e-9), vy)
    else:
        vx_use = vx
        vy_use = vy

    angles_rad = (0.5 * np.arctan2(vx_use, vy_use) + (math.pi / 2.0)) % math.pi
    # Guard float edge where mod pi returns ~pi
    angles_rad = np.where(angles_rad >= math.pi - 1e-12, 0.0, angles_rad)

    angles_deg = np.degrees(angles_rad) % 180.0
    angles_deg = np.where(angles_deg >= 180.0 - 1e-9, 0.0, angles_deg)

    # Zero-out invalid background block reliability if energy is negligible
    reliability = np.where(valid_mask, reliability, 0.0)

    result = OrientationFieldResult(
        block_size=bs,
        rows=rows,
        cols=cols,
        unit="degrees",
        range="[0, 180)",
        angles_deg=[[round(float(val), 4) for val in row] for row in angles_deg],
        reliability=[[round(float(val), 4) for val in row] for row in reliability],
        valid_mask=[[bool(val) for val in row] for row in valid_mask],
    )

    return OrientationFieldData(
        angles_rad=angles_rad,
        angles_deg=angles_deg,
        reliability=reliability,
        valid_mask=valid_mask,
        vx_raw=vx,
        vy_raw=vy,
        result=result,
    )
