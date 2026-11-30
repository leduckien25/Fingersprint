"""Unit tests verifying mathematical correctness of every feature extractor."""

from __future__ import annotations

import json
import math

import numpy as np

from fingerprint_extractor.alignment import compute_alignment_axis
from fingerprint_extractor.config import ExtractionConfig
from fingerprint_extractor.minutiae import extract_minutiae, zhang_suen_thinning
from fingerprint_extractor.models import MinutiaPoint, Point2D, SingularPoint, SingularPointsResult
from fingerprint_extractor.orientation import compute_orientation_field
from fingerprint_extractor.pattern_classifier import classify_pattern
from fingerprint_extractor.pipeline import extract_features_from_array
from fingerprint_extractor.preprocessing import preprocess_array
from fingerprint_extractor.ridge_count import count_ridges_between
from fingerprint_extractor.singular_points import SingularPointsData, detect_singular_points
from fingerprint_extractor.triangles import extract_knn_triangles


def _make_sine_ridges(angle_deg: float, period: float = 6.0, h: int = 103, w: int = 96) -> np.ndarray:
    """Create clean synthetic parallel ridges running along angle_deg in image coords."""
    theta = math.radians(angle_deg)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Normal direction perpendicular to ridge tangent (cos theta, sin theta)
    v_perp = -xx * math.sin(theta) + yy * math.cos(theta)
    wave = np.cos(2.0 * math.pi * v_perp / period)
    # Dark ridges (30) on white valleys (240)
    img = np.where(wave > 0, 30.0, 240.0)
    # Add light white outer border so ROI is centered
    img[:6, :] = 250.0
    img[-6:, :] = 250.0
    img[:, :6] = 250.0
    img[:, -6:] = 250.0
    return img.astype(np.uint8)


def test_orientation_field_known_angles():
    cfg = ExtractionConfig(auto_detect_frame=False, smooth_orientation=False)
    for expected_deg in (0.0, 45.0, 90.0, 135.0):
        img = _make_sine_ridges(expected_deg)
        pre = preprocess_array(img, cfg)
        ori = compute_orientation_field(pre, cfg)
        assert ori.angles_deg.shape == (12, 12)
        center_angles = ori.angles_deg[3:9, 3:9]
        # Circular distance mod 180 deg
        diffs = np.abs(((center_angles - expected_deg + 90.0) % 180.0) - 90.0)
        assert float(np.median(diffs)) < 3.5, f"Angle mismatch for {expected_deg}: {center_angles}"


def test_poincare_singular_points_synthetic():
    # Construct an analytical orientation field for:
    # 1) Loop core (+1/2) at block (5, 5): theta = 0.5 * atan2(y, x) -> Wait:
    # Check clockwise traversal in (i=row, j=col): atan2(di, dj) increases +2pi clockwise,
    # so theta = 0.5 * atan2(di, dj) yields P = +0.5!
    # And theta = -0.5 * atan2(di, dj) yields P = -0.5 (Delta)!
    # And theta = atan2(di, dj) yields P = +1.0 (Whorl)!
    cfg = ExtractionConfig()
    rows, cols = 12, 12
    valid = np.ones((rows, cols), dtype=bool)
    ii, jj = np.mgrid[0:rows, 0:cols]

    from fingerprint_extractor.orientation import OrientationFieldData
    from fingerprint_extractor.models import OrientationFieldResult

    def make_ori(angles: np.ndarray) -> OrientationFieldData:
        ang = angles % math.pi
        deg = np.degrees(ang) % 180.0
        res = OrientationFieldResult(
            block_size=8,
            rows=rows,
            cols=cols,
            unit="degrees",
            range="[0, 180)",
            angles_deg=deg.tolist(),
            reliability=np.ones((rows, cols)).tolist(),
            valid_mask=valid.tolist(),
        )
        return OrientationFieldData(
            angles_rad=ang,
            angles_deg=deg,
            reliability=np.ones((rows, cols)),
            valid_mask=valid,
            vx_raw=np.zeros((rows, cols)),
            vy_raw=np.zeros((rows, cols)),
            result=res,
        )

    # Core (+1/2) near (5.5, 5.5) (avoiding atan2(0,0) on integer cell centers)
    core_angles = 0.5 * np.arctan2(ii - 5.5, jj - 5.5)
    sp_core = detect_singular_points(make_ori(core_angles), cfg)
    assert sp_core.result.core is not None
    assert 5 <= sp_core.result.core.block_row <= 6
    assert 5 <= sp_core.result.core.block_col <= 6
    assert abs(sp_core.result.core.poincare_index - 0.5) < 0.05
    assert sp_core.result.delta is None
    assert classify_pattern(sp_core, is_extractable=True, config=cfg).code == 1

    # Delta (-1/2) near (7.5, 6.5)
    delta_angles = -0.5 * np.arctan2(ii - 7.5, jj - 6.5)
    sp_delta = detect_singular_points(make_ori(delta_angles), cfg)
    assert sp_delta.result.delta is not None
    assert 7 <= sp_delta.result.delta.block_row <= 8
    assert 6 <= sp_delta.result.delta.block_col <= 7
    assert abs(sp_delta.result.delta.poincare_index + 0.5) < 0.05

    # Whorl (+1) centered at (5, 6) so 8-neighbor steps are 45 deg (< 90 deg Nyquist limit)
    whorl_angles = np.arctan2(ii - 5.0, jj - 6.0)
    sp_whorl = detect_singular_points(make_ori(whorl_angles), cfg)
    assert sp_whorl.result.core is not None
    assert abs(sp_whorl.result.core.block_row - 5) <= 1
    assert abs(sp_whorl.result.core.block_col - 6) <= 1
    assert any(abs(c.poincare_index - 1.0) < 0.05 for c in sp_whorl.result.cores)
    assert classify_pattern(sp_whorl, is_extractable=True, config=cfg).code == 2

    # Arch (0) uniform field
    arch_angles = np.zeros((rows, cols), dtype=np.float64)
    sp_arch = detect_singular_points(make_ori(arch_angles), cfg)
    assert sp_arch.result.core is None and sp_arch.result.delta is None
    assert classify_pattern(sp_arch, is_extractable=True, config=cfg).code == 0


def test_alignment_axis_all_four_cases():
    img = _make_sine_ridges(0.0)
    pre = preprocess_array(img, ExtractionConfig(auto_detect_frame=False))

    # Case 1: Core=(40, 40), Delta=(60, 60) -> 45 deg
    sp1 = SingularPointsResult(
        core=SingularPoint(x=40, y=40, block_row=4, block_col=4, poincare_index=0.5),
        delta=SingularPoint(x=60, y=60, block_row=7, block_col=7, poincare_index=-0.5),
        cores=[],
        deltas=[],
        core_status="determined",
        delta_status="determined",
    )
    a1 = compute_alignment_axis(pre, sp1, is_extractable=True)
    assert a1.case == 1
    assert a1.method == "core_delta"
    assert a1.status == "determined"
    assert set(a1.reference_points.keys()) == {"core", "delta"}
    assert abs(a1.angle_deg - 45.0) < 1e-3

    # Case 2: Core only -> symmetric ROI gives ~90 deg vertical axis
    sp2 = SingularPointsResult(
        core=SingularPoint(x=48, y=52, block_row=6, block_col=5, poincare_index=0.5),
        delta=None,
        cores=[],
        deltas=[],
        core_status="determined",
        delta_status="undetermined",
    )
    a2 = compute_alignment_axis(pre, sp2, is_extractable=True)
    assert a2.case == 2
    assert a2.method == "core_midpoint"
    assert a2.status == "determined"
    assert set(a2.reference_points.keys()) == {"core", "M", "A", "B"}
    assert a2.angle_deg is not None and 80.0 <= a2.angle_deg <= 100.0

    # Case 3: Delta only -> circumcenter O above Delta gives ~90 deg
    sp3 = SingularPointsResult(
        core=None,
        delta=SingularPoint(x=48, y=80, block_row=9, block_col=5, poincare_index=-0.5),
        cores=[],
        deltas=[],
        core_status="undetermined",
        delta_status="determined",
    )
    a3 = compute_alignment_axis(pre, sp3, is_extractable=True)
    assert a3.case == 3
    assert a3.method == "delta_circumcenter"
    assert a3.status == "determined"
    assert set(a3.reference_points.keys()) == {"delta", "O", "A", "B", "C"}
    assert a3.angle_deg is not None and 80.0 <= a3.angle_deg <= 100.0

    # Case 4: Neither Core nor Delta -> bisector of angle AOB
    sp4 = SingularPointsResult(
        core=None,
        delta=None,
        cores=[],
        deltas=[],
        core_status="undetermined",
        delta_status="undetermined",
    )
    a4 = compute_alignment_axis(pre, sp4, is_extractable=True)
    assert a4.case == 4
    assert a4.method == "arch_bisector"
    assert a4.status == "determined"
    assert set(a4.reference_points.keys()) == {"O", "A", "B", "C"}
    assert a4.angle_deg is not None and 80.0 <= a4.angle_deg <= 100.0


def test_zhang_suen_and_crossing_number_minutiae():
    # Create a 3px thick Y-bifurcation + 1 isolated ridge ending inside ROI
    binary = np.zeros((103, 96), dtype=np.uint8)
    # Horizontal thick ridge stopping at x=50 (ending) and branching on right
    binary[49:52, 20:51] = 1
    # Branching Y starting at (x=50, y=50) going up-right and down-right
    for dx in range(1, 25):
        y_up = int(round(50 - 0.5 * dx))
        y_dn = int(round(50 + 0.5 * dx))
        binary[y_up - 1 : y_up + 2, 50 + dx] = 1
        binary[y_dn - 1 : y_dn + 2, 50 + dx] = 1

    skel = zhang_suen_thinning(binary)
    # Check 1px thinning reduced pixel count substantially and kept connectivity
    assert 0 < int(np.sum(skel)) < int(np.sum(binary))

    # Build a synthetic preprocessed container where interior mask covers [10:93, 10:86]
    pre = preprocess_array(np.full((103, 96), 255, dtype=np.uint8), ExtractionConfig(auto_detect_frame=False))
    pre.roi_mask[:] = True
    pre.roi_interior_mask[:] = False
    pre.roi_interior_mask[10:93, 10:86] = True

    res = extract_minutiae(binary, pre, ExtractionConfig(spur_prune_length_px=2, min_minutia_pair_distance_px=3.0))
    types = [p.type for p in res.result.points]
    # Expect 3 ridge endings (left tail + 2 right branch tips) and 1 bifurcation (at the Y junction)
    assert types.count(0) == 3
    assert types.count(1) == 1


def test_knn_triangles_right_triangle_exact():
    pts = [
        MinutiaPoint(id=1, x=10, y=10, type=0, type_name="ending"),
        MinutiaPoint(id=2, x=13, y=10, type=1, type_name="bifurcation"),
        MinutiaPoint(id=3, x=10, y=14, type=0, type_name="ending"),
    ]
    res = extract_knn_triangles(pts)
    assert res.count == 3
    first = res.items[0]
    assert first.sides_px == [3.0, 4.0, 5.0]
    assert abs(sum(first.angles_deg) - 180.0) < 1e-3
    assert abs(first.angles_deg[2] - 90.0) < 1e-3
    # Opposite d=3 (between id1 and id2) is id3 (type 0);
    # Opposite d=4 (between id1 and id3) is id2 (type 1);
    # Opposite d=5 (between id2 and id3) is id1 (type 0).
    assert first.types == [0, 1, 0]
    assert len(first.vector_9) == 9


def test_ridge_count_formula():
    skel = np.zeros((30, 30), dtype=np.uint8)
    roi = np.ones((30, 30), dtype=bool)
    # Place endpoints at (5, 15) and (25, 15) and 2 crossing ridges at x=12 and x=18
    skel[15, 5] = 1
    skel[10:21, 12] = 1
    skel[10:21, 18] = 1
    skel[15, 25] = 1

    m1 = MinutiaPoint(id=1, x=5, y=15, type=0, type_name="ending")
    m2 = MinutiaPoint(id=2, x=25, y=15, type=0, type_name="ending")
    rc, status = count_ridges_between(m1, m2, skel, roi, min_valid_ratio=0.85)
    assert status == "determined"
    # 0->1 transitions at x=12, x=18, and arriving at endpoint x=25 -> 3 transitions per exact Section 2.2.c formula
    assert rc == 3


def test_pipeline_json_roundtrip():
    img = _make_sine_ridges(30.0)
    feat = extract_features_from_array(img, ExtractionConfig(auto_detect_frame=False))
    raw_json = feat.to_json()
    parsed = json.loads(raw_json)
    assert set(parsed.keys()) == {"global_features", "local_features"}
    gf = parsed["global_features"]
    assert len(gf["orientation_field"]) == 12
    assert len(gf["orientation_field"][0]) == 12
    assert gf["singular_points"] == {"core": None, "delta": None}
    assert gf["pattern_class"] == 0
