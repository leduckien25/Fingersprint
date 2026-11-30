"""Configuration constants and tunable pipeline parameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """Configuration for fingerprint feature extraction.

    Default dimensions and thresholds follow the specification in CSDLDPT03:
    - Canonical image size: 103 rows x 96 cols (height x width).
    - Block grid size: 8x8 pixels -> 12x12 blocks (dropping 7 bottom remainder rows).
    """

    expected_height: int = 103
    expected_width: int = 96
    resize_to_expected: bool = True

    # Frame artifact detection (handles SOCOFing 2px gray top/left + 4px black right/bottom frame)
    auto_detect_frame: bool = True
    max_frame_margin_px: int = 6

    # Foreground ROI segmentation
    roi_variance_threshold: float = 120.0
    roi_dark_pixel_threshold: int = 215
    roi_min_dark_ratio: float = 0.04
    roi_morph_kernel_size: int = 7

    # Orientation field (Section 2.1.a)
    block_size: int = 8
    smooth_orientation: bool = True
    orientation_smooth_sigma: float = 0.85
    min_gradient_energy: float = 1e-3
    min_block_coherence: float = 0.12

    # Singular points / Poincaré index (Section 2.1.b)
    poincare_tolerance: float = 0.15
    whorl_radius_blocks: int = 2
    singular_merge_distance_blocks: float = 1.5
    core_border_margin_blocks: int = 1

    # Ridge enhancement & binarization (Chapter 1 + Section 2.1.a -> 2.2.a)
    clahe_clip_limit: float = 2.5
    clahe_tile_grid: tuple[int, int] = (4, 4)
    gabor_ksize: int = 11
    gabor_sigma_x: float = 2.2
    gabor_sigma_y: float = 2.8
    default_ridge_period_px: float = 6.0
    min_ridge_period_px: float = 3.5
    max_ridge_period_px: float = 11.0
    min_component_area_px: int = 6

    # Minutiae extraction & filtering (Section 2.2.a)
    roi_minutiae_erode_px: int = 4
    spur_prune_length_px: int = 3
    min_minutia_pair_distance_px: float = 3.5

    # Local k-NN triangles (Section 2.2.b)
    triangle_k: int = 2
    min_triangle_area_px2: float = 1.0

    # Ridge count (Section 2.2.c)
    ridge_count_mode: str = "knn"  # "knn" or "all"
    ridge_count_k: int = 5
    ridge_count_min_valid_ratio: float = 0.85
