"""End-to-end fingerprint feature extraction pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .alignment import compute_alignment_axis
from .config import ExtractionConfig
from .minutiae import extract_minutiae
from .models import (
    FingerprintFeatures,
    GlobalFeatures,
    LocalFeatures,
)
from .orientation import compute_orientation_field
from .pattern_classifier import classify_pattern
from .preprocessing import (
    PreprocessedImage,
    enhance_and_binarize_ridges,
    preprocess_array,
    preprocess_image,
)
from .ridge_count import extract_ridge_counts
from .singular_points import detect_singular_points
from .triangles import extract_knn_triangles


def extract_features_from_preprocessed(
    preprocessed: PreprocessedImage,
    config: ExtractionConfig | None = None,
) -> FingerprintFeatures:
    """Run all global and local feature extractors on a preprocessed fingerprint image."""
    cfg = config or ExtractionConfig()
    h, w = preprocessed.raw_gray.shape

    # 1. Global: Orientation Field (Section 2.1.a)
    orientation_data = compute_orientation_field(preprocessed, cfg)

    fg_blocks = int(np.sum(orientation_data.valid_mask))
    valid_rels = orientation_data.reliability[orientation_data.valid_mask]
    mean_coherence = float(np.mean(valid_rels)) if valid_rels.size > 0 else 0.0
    is_extractable = fg_blocks >= 12 and mean_coherence >= 0.08

    # 2. Ridge enhancement & binarization guided by Orientation Field (Chapter 1 + 2.1.a)
    if is_extractable:
        binary_ridges, ridge_period = enhance_and_binarize_ridges(
            preprocessed,
            orientation_data.angles_rad,
            orientation_data.valid_mask,
            cfg,
        )
    else:
        binary_ridges = np.zeros((h, w), dtype=np.uint8)
        ridge_period = None

    # 3. Global: Singular Points via Poincaré Index (Section 2.1.b)
    singular_data = detect_singular_points(orientation_data, cfg)

    # 4. Global: Pattern Classification (Section 2.1.c)
    pattern_result = classify_pattern(singular_data, is_extractable=is_extractable, config=cfg)

    sp_res = singular_data.result
    if not is_extractable:
        sp_res.core = None
        sp_res.delta = None
        sp_res.cores = []
        sp_res.deltas = []
        sp_res.core_status = "undetermined"
        sp_res.delta_status = "undetermined"
    else:
        if sp_res.cores:
            sp_res.core_status = "determined"
        elif pattern_result.code == 0:
            sp_res.core_status = "none"
        else:
            sp_res.core_status = "undetermined"

        if sp_res.deltas:
            sp_res.delta_status = "determined"
        elif pattern_result.code == 0:
            sp_res.delta_status = "none"
        else:
            sp_res.delta_status = "undetermined"

    # 5. Global: Reference Alignment Axis (Section 2.1.d)
    alignment_result = compute_alignment_axis(
        preprocessed,
        singular_data.result,
        is_extractable=is_extractable,
        binary_ridges=binary_ridges if is_extractable else None,
    )

    # 6. Local: Minutiae via Zhang-Suen + Crossing Number (Section 2.2.a)
    if is_extractable:
        minutiae_data = extract_minutiae(binary_ridges, preprocessed, cfg)
        minutiae_result = minutiae_data.result
        # 7. Local: k-NN (k=2) Minutia Triangles (Section 2.2.b)
        triangles_result = extract_knn_triangles(minutiae_result.points, cfg)
        # 8. Local: Inter-Minutia Ridge Counts (Section 2.2.c)
        ridge_counts_result = extract_ridge_counts(
            minutiae_result.points,
            minutiae_data.skeleton,
            preprocessed,
            cfg,
        )
    else:
        from .models import MinutiaeResult, RidgeCountsResult, TrianglesResult

        minutiae_result = MinutiaeResult(count=0, ending_count=0, bifurcation_count=0, points=[])
        triangles_result = TrianglesResult(k=cfg.triangle_k, count=0, items=[])
        ridge_counts_result = RidgeCountsResult(
            mode=cfg.ridge_count_mode,
            k_neighbors=cfg.ridge_count_k,
            count=0,
            items=[],
        )

    return FingerprintFeatures(
        is_extractable=is_extractable,
        global_features=GlobalFeatures(
            orientation_field=orientation_data.result,
            singular_points=singular_data.result,
            pattern_class=pattern_result,
            alignment_axis=alignment_result,
        ),
        local_features=LocalFeatures(
            minutiae=minutiae_result,
            triangles=triangles_result,
            ridge_counts=ridge_counts_result,
        ),
    )


def extract_features(
    image_path: str | Path,
    config: ExtractionConfig | None = None,
) -> FingerprintFeatures:
    """Extract all global and local fingerprint features from an image file path."""
    preprocessed = preprocess_image(Path(image_path), config=config)
    return extract_features_from_preprocessed(preprocessed, config=config)


def extract_features_dict(
    image_path: str | Path,
    config: ExtractionConfig | None = None,
) -> dict[str, Any]:
    """Convenience helper returning the extracted features as a JSON-ready dict."""
    return extract_features(image_path, config=config).to_dict()


def extract_features_from_array(
    gray: np.ndarray,
    config: ExtractionConfig | None = None,
) -> FingerprintFeatures:
    """Extract features from an in-memory 2D grayscale image array."""
    preprocessed = preprocess_array(gray, config=config)
    return extract_features_from_preprocessed(preprocessed, config=config)
