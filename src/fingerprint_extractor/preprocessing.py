"""Image loading, frame artifact cleanup, ROI segmentation, and ridge enhancement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks

from .config import ExtractionConfig


@dataclass(slots=True)
class PreprocessedImage:
    """Intermediate arrays produced by preprocessing for downstream feature extractors."""

    raw_gray: np.ndarray  # uint8 (H, W)
    clean_gray: np.ndarray  # uint8 (H, W), frame artifacts replaced via border replication
    valid_frame_mask: np.ndarray  # bool (H, W), False on synthetic frame border rows/cols
    roi_mask: np.ndarray  # bool (H, W), fingerprint foreground region
    roi_interior_mask: np.ndarray  # bool (H, W), eroded ROI safe for minutiae


def load_grayscale_image(
    image_path: str | Path,
    config: ExtractionConfig,
) -> np.ndarray:
    """Load an image file into a canonical 2D uint8 grayscale array."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        # Convert RGBA/BGRA/RGB/L cleanly to single-channel luminance
        gray_img = img.convert("L")
        arr = np.asarray(gray_img, dtype=np.uint8)

    if config.resize_to_expected and (
        arr.shape[0] != config.expected_height or arr.shape[1] != config.expected_width
    ):
        interp = (
            cv2.INTER_AREA
            if arr.shape[0] >= config.expected_height and arr.shape[1] >= config.expected_width
            else cv2.INTER_CUBIC
        )
        arr = cv2.resize(
            arr,
            (config.expected_width, config.expected_height),
            interpolation=interp,
        )

    return arr


def _is_uniform_frame_strip(line: np.ndarray, trim: int = 0) -> bool:
    """Return True if a 1D perimeter row/col looks like a synthetic gray/black border strip."""
    core = line[trim:-trim] if trim > 0 and line.size > 2 * trim else line
    std = float(np.std(core))
    if std > 8.0:
        return False
    med = float(np.median(core))
    # Black border (<= 25) or medium gray border (80..185), never pure white background (>200).
    return med <= 25.0 or (80.0 <= med <= 185.0)


def detect_frame_margins(gray: np.ndarray, max_margin: int) -> tuple[int, int, int, int]:
    """Detect synthetic uniform border strips (top, bottom, left, right) in pixels."""
    h, w = gray.shape
    limit_y = min(max_margin, h // 4)
    limit_x = min(max_margin, w // 4)
    trim_x = min(max_margin, w // 6)
    trim_y = min(max_margin, h // 6)

    top = 0
    for r in range(limit_y):
        if _is_uniform_frame_strip(gray[r, :], trim=trim_x):
            top += 1
        else:
            break

    bottom = 0
    for r in range(h - 1, h - 1 - limit_y, -1):
        if _is_uniform_frame_strip(gray[r, :], trim=trim_x):
            bottom += 1
        else:
            break

    left = 0
    for c in range(limit_x):
        if _is_uniform_frame_strip(gray[:, c], trim=trim_y):
            left += 1
        else:
            break

    right = 0
    for c in range(w - 1, w - 1 - limit_x, -1):
        if _is_uniform_frame_strip(gray[:, c], trim=trim_y):
            right += 1
        else:
            break

    return top, bottom, left, right


def build_clean_gray_and_frame_mask(
    gray: np.ndarray,
    config: ExtractionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace artificial perimeter frame strips via edge replication without shifting coords."""
    h, w = gray.shape
    valid_frame_mask = np.ones((h, w), dtype=bool)
    if not config.auto_detect_frame:
        return gray.copy(), valid_frame_mask

    top, bottom, left, right = detect_frame_margins(gray, config.max_frame_margin_px)
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return gray.copy(), valid_frame_mask

    y0, y1 = top, h - bottom
    x0, x1 = left, w - right
    if y1 <= y0 + 8 or x1 <= x0 + 8:
        return gray.copy(), valid_frame_mask

    valid_frame_mask[:y0, :] = False
    valid_frame_mask[y1:, :] = False
    valid_frame_mask[:, :x0] = False
    valid_frame_mask[:, x1:] = False

    interior = gray[y0:y1, x0:x1]
    clean = cv2.copyMakeBorder(
        interior,
        top=top,
        bottom=bottom,
        left=left,
        right=right,
        borderType=cv2.BORDER_REPLICATE,
    )
    return clean, valid_frame_mask


def segment_fingerprint_roi(
    clean_gray: np.ndarray,
    valid_frame_mask: np.ndarray,
    config: ExtractionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment the foreground fingerprint region and an eroded interior mask."""
    h, w = clean_gray.shape
    img_f = clean_gray.astype(np.float32)

    # Local mean and variance over a 7x7 Gaussian window (roughly one ridge period).
    local_mean = gaussian_filter(img_f, sigma=2.0)
    local_sq_mean = gaussian_filter(img_f * img_f, sigma=2.0)
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)

    dark_mask = (img_f < config.roi_dark_pixel_threshold).astype(np.float32)
    dark_density = gaussian_filter(dark_mask, sigma=2.5)

    # Foreground contains alternating dark ridges and bright valleys -> high local variance + ridge ink.
    dark_ink = (img_f < 185.0).astype(np.float32)
    ink_density = gaussian_filter(dark_ink, sigma=2.5)

    raw_fg = (
        (local_var >= config.roi_variance_threshold * 1.4)
        | ((local_var >= config.roi_variance_threshold) & (ink_density >= 0.06))
        | ((local_var >= config.roi_variance_threshold * 0.5) & (dark_density >= config.roi_min_dark_ratio) & (ink_density >= 0.03))
    )
    raw_fg &= valid_frame_mask

    fg_u8 = raw_fg.astype(np.uint8)
    k = config.roi_morph_kernel_size
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel_close)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, kernel_open)

    # Keep only the largest connected component (the fingerprint) and fill interior holes.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = int(np.argmax(areas)) + 1
        roi_mask = labels == largest_label
    else:
        roi_mask = fg_u8.astype(bool)

    roi_mask = binary_fill_holes(roi_mask) & valid_frame_mask

    # Eroded interior mask for minutiae (avoids fake endings along silhouette / image crop edges).
    erode_r = max(1, config.roi_minutiae_erode_px)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
    # Pad image bottom slightly as True? No: ridges hitting the bottom crop edge create artificial endings too,
    # so erode against BOTH background and image edges cleanly.
    padded = np.pad(roi_mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)
    eroded = cv2.erode(padded, erode_kernel)[1:-1, 1:-1] > 0

    roi_interior_mask = eroded & valid_frame_mask
    # Ensure a tiny safety border inside valid_frame_mask
    roi_interior_mask[:1, :] = False
    roi_interior_mask[h - 1 :, :] = False
    roi_interior_mask[:, :1] = False
    roi_interior_mask[:, w - 1 :] = False

    return roi_mask, roi_interior_mask


def preprocess_image(
    image_path: str | Path,
    config: ExtractionConfig | None = None,
) -> PreprocessedImage:
    """Run full preprocessing: load grayscale, remove frame artifacts, segment ROI."""
    cfg = config or ExtractionConfig()
    raw_gray = load_grayscale_image(image_path, cfg)
    clean_gray, valid_frame_mask = build_clean_gray_and_frame_mask(raw_gray, cfg)
    roi_mask, roi_interior_mask = segment_fingerprint_roi(clean_gray, valid_frame_mask, cfg)
    return PreprocessedImage(
        raw_gray=raw_gray,
        clean_gray=clean_gray,
        valid_frame_mask=valid_frame_mask,
        roi_mask=roi_mask,
        roi_interior_mask=roi_interior_mask,
    )


def preprocess_array(
    gray: np.ndarray,
    config: ExtractionConfig | None = None,
) -> PreprocessedImage:
    """Preprocess an already-loaded 2D grayscale numpy array (useful for tests)."""
    cfg = config or ExtractionConfig()
    if gray.ndim == 3:
        gray = gray[:, :, 0]
    raw_gray = gray.astype(np.uint8, copy=False)
    orig_h, orig_w = raw_gray.shape
    if cfg.resize_to_expected and (orig_h != cfg.expected_height or orig_w != cfg.expected_width):
        raw_gray = cv2.resize(
            raw_gray,
            (cfg.expected_width, cfg.expected_height),
            interpolation=cv2.INTER_AREA,
        )
    clean_gray, valid_frame_mask = build_clean_gray_and_frame_mask(raw_gray, cfg)
    roi_mask, roi_interior_mask = segment_fingerprint_roi(clean_gray, valid_frame_mask, cfg)
    return PreprocessedImage(
        raw_gray=raw_gray,
        clean_gray=clean_gray,
        valid_frame_mask=valid_frame_mask,
        roi_mask=roi_mask,
        roi_interior_mask=roi_interior_mask,
    )


def normalize_ridge_signal(clean_gray: np.ndarray, roi_mask: np.ndarray, cfg: ExtractionConfig) -> np.ndarray:
    """Normalize local illumination so ridges are positive (>0) and valleys are negative (<0)."""
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_tile_grid)
    eq = clahe.apply(clean_gray).astype(np.float32)

    local_mean = gaussian_filter(eq, sigma=3.5)
    local_sq_mean = gaussian_filter(eq * eq, sigma=3.5)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))

    # Dark ridges have eq < local_mean -> positive ridge signal.
    signal = (local_mean - eq) / (local_std + 12.0)
    if np.any(roi_mask):
        signal = signal * roi_mask.astype(np.float32)
    return signal


def estimate_ridge_period(
    ridge_signal: np.ndarray,
    orientation_rad: np.ndarray,
    valid_blocks: np.ndarray,
    cfg: ExtractionConfig,
) -> float:
    """Estimate mean ridge-to-ridge period (wavelength in pixels) over valid oriented blocks."""
    h, w = ridge_signal.shape
    bs = cfg.block_size
    periods: list[float] = []

    rows, cols = valid_blocks.shape
    for bi in range(1, rows - 1):
        for bj in range(1, cols - 1):
            if not valid_blocks[bi, bj]:
                continue
            cy = bi * bs + bs // 2
            cx = bj * bs + bs // 2
            if cy - 8 < 0 or cy + 8 >= h or cx - 8 < 0 or cx + 8 >= w:
                continue

            theta = float(orientation_rad[bi, bj])
            # Sample x-signature perpendicular to ridge direction: normal vector (-sin, cos)
            nx = -math.sin(theta)
            ny = math.cos(theta)
            tx = math.cos(theta)
            ty = math.sin(theta)

            # Average across 5 parallel lines along the ridge to suppress noise.
            t_offsets = np.linspace(-4.0, 4.0, 5)
            n_offsets = np.arange(-8.0, 9.0, 1.0)
            xs = cx + n_offsets[:, None] * nx + t_offsets[None, :] * tx
            ys = cy + n_offsets[:, None] * ny + t_offsets[None, :] * ty
            xi = np.clip(np.round(xs).astype(int), 0, w - 1)
            yi = np.clip(np.round(ys).astype(int), 0, h - 1)
            profile = ridge_signal[yi, xi].mean(axis=1)
            profile_smooth = gaussian_filter1d(profile, sigma=0.65)

            peaks, _ = find_peaks(profile_smooth, distance=4, prominence=0.10)
            if len(peaks) >= 2:
                diffs = np.diff(peaks)
                valid_diffs = diffs[
                    (diffs >= cfg.min_ridge_period_px) & (diffs <= cfg.max_ridge_period_px)
                ]
                if len(valid_diffs) > 0:
                    periods.append(float(np.median(valid_diffs)))

    if not periods:
        return cfg.default_ridge_period_px
    med = float(np.median(periods))
    return float(np.clip(med, cfg.min_ridge_period_px, cfg.max_ridge_period_px))


def _make_gabor_kernel(theta_rad: float, lambd: float, ksize: int, sigma_x: float, sigma_y: float) -> np.ndarray:
    """Create a zero-mean 2D Gabor kernel aligned along ridge tangent theta_rad."""
    half = ksize // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    # u_along lies along ridge tangent (smooths along ridge); v_perp is normal to ridge (bandpass).
    u_along = x * cos_t + y * sin_t
    v_perp = -x * sin_t + y * cos_t

    gaussian = np.exp(-0.5 * ((u_along**2) / (sigma_y**2) + (v_perp**2) / (sigma_x**2)))
    kernel = gaussian * np.cos((2.0 * math.pi * v_perp) / lambd)
    kernel -= kernel.mean()
    norm = np.linalg.norm(kernel)
    if norm > 1e-8:
        kernel /= norm
    return kernel.astype(np.float32)


@lru_cache(maxsize=64)
def _build_gabor_bank(
    num_bins: int,
    period_q: float,
    ksize: int,
    sigma_x: float,
    sigma_y: float,
) -> tuple[np.ndarray, ...]:
    """Cache the 16-orientation Gabor kernel bank for quantized ridge periods."""
    bank_angles = np.linspace(0.0, math.pi, num_bins, endpoint=False)
    return tuple(
        _make_gabor_kernel(float(angle), period_q, ksize, sigma_x, sigma_y)
        for angle in bank_angles
    )


def enhance_and_binarize_ridges(
    preprocessed: PreprocessedImage,
    orientation_rad: np.ndarray,
    valid_blocks: np.ndarray,
    config: ExtractionConfig | None = None,
) -> tuple[np.ndarray, float]:
    """Enhance ridges using the orientation field (oriented Gabor filter bank) and binarize.

    Returns:
        binary_ridges: uint8 array in {0, 1} of shape (H, W), 1 = ridge, 0 = valley/background.
        ridge_period_px: estimated average ridge-to-ridge spacing in pixels.
    """
    cfg = config or ExtractionConfig()
    signal = normalize_ridge_signal(preprocessed.clean_gray, preprocessed.roi_mask, cfg)
    period = estimate_ridge_period(signal, orientation_rad, valid_blocks, cfg)

    # Precompute/cache a 16-orientation Gabor filter bank (11.25 deg step) for fast filtering.
    num_bins = 16
    period_q = round(period, 1)
    # Scale sigma mildly with estimated ridge period so thick & thin ridges both resolve cleanly.
    sigma_x = round(max(1.4, period_q * 0.34), 3)
    sigma_y = round(max(1.8, period_q * 0.48), 3)
    kernels = _build_gabor_bank(num_bins, period_q, cfg.gabor_ksize, sigma_x, sigma_y)

    responses = np.empty((num_bins, signal.shape[0], signal.shape[1]), dtype=np.float32)
    for idx, kernel in enumerate(kernels):
        responses[idx] = cv2.filter2D(signal, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)

    # Upsample block orientation map smoothly using doubled-angle interpolation per pixel.
    bs = cfg.block_size
    h, w = signal.shape
    rows, cols = orientation_rad.shape
    sin2 = np.sin(2.0 * orientation_rad).astype(np.float32)
    cos2 = np.cos(2.0 * orientation_rad).astype(np.float32)

    # Resize 12x12 doubled-angle maps to the 96x96 block grid, then pad remaining bottom rows cleanly.
    grid_h, grid_w = rows * bs, cols * bs
    sin2_px = np.zeros((h, w), dtype=np.float32)
    cos2_px = np.zeros((h, w), dtype=np.float32)
    sin2_px[:grid_h, :grid_w] = cv2.resize(sin2, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    cos2_px[:grid_h, :grid_w] = cv2.resize(cos2, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    if h > grid_h:
        sin2_px[grid_h:, :grid_w] = sin2_px[grid_h - 1 : grid_h, :grid_w]
        cos2_px[grid_h:, :grid_w] = cos2_px[grid_h - 1 : grid_h, :grid_w]

    px_theta = (0.5 * np.arctan2(sin2_px, cos2_px)) % math.pi
    bin_idx = np.round((px_theta / math.pi) * num_bins).astype(np.int32) % num_bins

    yy, xx = np.indices((h, w))
    enhanced = responses[bin_idx, yy, xx]

    # Threshold positive Gabor ridge response cleanly while ignoring faint valley smudges.
    enhanced_u = np.where(preprocessed.roi_mask, enhanced, -1.0)
    binary = ((enhanced_u > 0.12) & preprocessed.roi_mask).astype(np.uint8)

    # Remove tiny isolated specks (noise) while preserving real ridge segments.
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_cc > 1:
        keep = np.zeros(num_cc, dtype=bool)
        keep[1:] = cc_stats[1:, cv2.CC_STAT_AREA] >= cfg.min_component_area_px
        binary = keep[cc_labels].astype(np.uint8)

    # Fill isolated 1-pixel holes inside ridges so thinning doesn't create spurious micro-loops.
    inv = (1 - binary) & preprocessed.roi_mask.astype(np.uint8)
    num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if num_h > 1:
        fill_hole = np.zeros(num_h, dtype=bool)
        fill_hole[1:] = h_stats[1:, cv2.CC_STAT_AREA] <= 2
        binary = np.where(fill_hole[h_labels], 1, binary).astype(np.uint8)

    binary &= preprocessed.roi_mask.astype(np.uint8)
    return binary, period
