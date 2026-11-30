"""Section 2.1.d: Reference Alignment Axis angle extraction across all 4 singularity cases."""

from __future__ import annotations

import math

import numpy as np

from .models import AlignmentAxisResult, Point2D, SingularPointsResult
from .preprocessing import PreprocessedImage


def _find_upper_arch_points(
    preprocessed: PreprocessedImage,
    binary_ridges: np.ndarray | None = None,
) -> tuple[Point2D, Point2D, Point2D] | None:
    """Locate upper ridge/contour endpoints A, B and arch apex C in the upper fingerprint dome."""
    roi = preprocessed.roi_mask
    if not np.any(roi):
        return None

    ys, xs = np.nonzero(roi)
    y_min, y_max = int(ys.min()), int(ys.max())
    height = y_max - y_min + 1
    if height < 16:
        return None

    # Prefer extracting A, B, C from a continuous upper ridge on the binary map if available.
    if binary_ridges is not None:
        upper_limit = y_min + max(12, int(height * 0.48))
        # Scan top half for longest horizontal-spanning upper ridge arch.
        best_pts: tuple[Point2D, Point2D, Point2D] | None = None
        best_span = 0
        # Evaluate connected components in upper region.
        upper_band = binary_ridges[y_min:upper_limit, :]
        import cv2

        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(upper_band, connectivity=8)
        for lbl in range(1, num_cc):
            span_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if span_w < 20 or area < 20:
                continue
            comp_ys, comp_xs = np.nonzero(labels == lbl)
            comp_ys = comp_ys + y_min
            x_left = int(comp_xs.min())
            x_right = int(comp_xs.max())
            y_left = float(np.mean(comp_ys[comp_xs == x_left]))
            y_right = float(np.mean(comp_ys[comp_xs == x_right]))
            y_apex = int(comp_ys.min())
            x_apex = float(np.mean(comp_xs[comp_ys == y_apex]))
            # Ensure genuine upward-convex arch (apex noticeably higher than endpoints).
            if max(y_left, y_right) - y_apex >= 3.0 and span_w > best_span:
                best_span = span_w
                best_pts = (
                    Point2D(x=round(float(x_left), 3), y=round(y_left, 3)),
                    Point2D(x=round(float(x_right), 3), y=round(y_right, 3)),
                    Point2D(x=round(x_apex, 3), y=round(float(y_apex), 3)),
                )
        if best_pts is not None:
            return best_pts

    # Fallback: derive A, B, C directly from the upper dome boundary of the segmented ROI mask.
    y_band = y_min + max(6, int(round(height * 0.30)))
    y_band = min(y_band, y_max)
    row_xs = np.nonzero(roi[y_band, :])[0]
    if len(row_xs) < 6:
        return None

    x_a = float(row_xs.min())
    x_b = float(row_xs.max())
    top_xs = np.nonzero(roi[y_min, :])[0]
    x_c = float(np.mean(top_xs))
    y_c = float(y_min)

    return (
        Point2D(x=round(x_a, 3), y=round(float(y_band), 3)),
        Point2D(x=round(x_b, 3), y=round(float(y_band), 3)),
        Point2D(x=round(x_c, 3), y=round(y_c, 3)),
    )


def _circumcenter(a: Point2D, b: Point2D, c: Point2D) -> Point2D | None:
    """Solve circumcenter O of triangle ABC from the distance equations in Section 2.1.d."""
    d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) < 1e-6:
        return None
    a2 = a.x * a.x + a.y * a.y
    b2 = b.x * b.x + b.y * b.y
    c2 = c.x * c.x + c.y * c.y
    ox = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d
    oy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d
    return Point2D(x=round(ox, 4), y=round(oy, 4))


def _angle_mod_pi_deg(dy: float, dx: float) -> float:
    """Compute atan2(dy, dx) mod pi in degrees within [0, 180)."""
    ang = math.atan2(dy, dx) % math.pi
    deg = math.degrees(ang) % 180.0
    if deg >= 180.0 - 1e-9:
        deg = 0.0
    return round(deg, 4)


def compute_alignment_axis(
    preprocessed: PreprocessedImage,
    singular_points: SingularPointsResult,
    is_extractable: bool,
    binary_ridges: np.ndarray | None = None,
) -> AlignmentAxisResult:
    """Compute alignment axis angle in [0, 180) degrees across Cases 1-4 (Section 2.1.d)."""
    if not is_extractable:
        return AlignmentAxisResult(
            angle_deg=None,
            unit="degrees",
            case=None,
            status="undetermined",
            method="undetermined",
            reference_points={},
        )

    core = singular_points.core
    delta = singular_points.delta

    # Case 1: Both Core and Delta exist
    if core is not None and delta is not None:
        p1 = Point2D(x=float(core.x), y=float(core.y))
        p2 = Point2D(x=float(delta.x), y=float(delta.y))
        dx = p2.x - p1.x
        dy = p2.y - p1.y
        if math.hypot(dx, dy) >= 1e-6:
            return AlignmentAxisResult(
                angle_deg=_angle_mod_pi_deg(dy, dx),
                unit="degrees",
                case=1,
                status="determined",
                method="core_delta",
                reference_points={"core": p1, "delta": p2},
            )

    arch_pts = _find_upper_arch_points(preprocessed, binary_ridges=binary_ridges)
    if arch_pts is None:
        return AlignmentAxisResult(
            angle_deg=None,
            unit="degrees",
            case=None,
            status="undetermined",
            method="undetermined",
            reference_points={},
        )
    pt_a, pt_b, pt_c = arch_pts

    # Case 2: Core exists, NO Delta -> midpoint M of AB
    if core is not None and delta is None:
        pt_m = Point2D(
            x=round((pt_a.x + pt_b.x) / 2.0, 4),
            y=round((pt_a.y + pt_b.y) / 2.0, 4),
        )
        p1 = Point2D(x=float(core.x), y=float(core.y))
        dx = pt_m.x - p1.x
        dy = pt_m.y - p1.y
        if math.hypot(dx, dy) < 1e-6:
            return AlignmentAxisResult(
                angle_deg=None,
                unit="degrees",
                case=2,
                status="undetermined",
                method="undetermined",
                reference_points={"core": p1, "A": pt_a, "B": pt_b, "M": pt_m},
            )
        return AlignmentAxisResult(
            angle_deg=_angle_mod_pi_deg(dy, dx),
            unit="degrees",
            case=2,
            status="determined",
            method="core_midpoint",
            reference_points={"core": p1, "M": pt_m, "A": pt_a, "B": pt_b},
        )

    # Cases 3 and 4 both require circumcenter O of triangle ABC
    pt_o = _circumcenter(pt_a, pt_b, pt_c)
    if pt_o is None:
        ref_pts = {"A": pt_a, "B": pt_b, "C": pt_c}
        if delta is not None:
            ref_pts["delta"] = Point2D(x=float(delta.x), y=float(delta.y))
        return AlignmentAxisResult(
            angle_deg=None,
            unit="degrees",
            case=3 if delta is not None else 4,
            status="undetermined",
            method="undetermined",
            reference_points=ref_pts,
        )

    # Case 3: Delta exists, NO Core -> vector Delta -> O
    if core is None and delta is not None:
        p1 = Point2D(x=float(delta.x), y=float(delta.y))
        dx = pt_o.x - p1.x
        dy = pt_o.y - p1.y
        if math.hypot(dx, dy) < 1e-6:
            return AlignmentAxisResult(
                angle_deg=None,
                unit="degrees",
                case=3,
                status="undetermined",
                method="undetermined",
                reference_points={"delta": p1, "O": pt_o, "A": pt_a, "B": pt_b, "C": pt_c},
            )
        return AlignmentAxisResult(
            angle_deg=_angle_mod_pi_deg(dy, dx),
            unit="degrees",
            case=3,
            status="determined",
            method="delta_circumcenter",
            reference_points={"delta": p1, "O": pt_o, "A": pt_a, "B": pt_b, "C": pt_c},
        )

    # Case 4: Neither Core nor Delta -> bisector of angle AOB
    theta_a = math.atan2(pt_a.y - pt_o.y, pt_a.x - pt_o.x)
    theta_b = math.atan2(pt_b.y - pt_o.y, pt_b.x - pt_o.x)
    # Interior bisector of rays OA and OB via unit vector sum (avoids branch-cut wrap ambiguity)
    bx = math.cos(theta_a) + math.cos(theta_b)
    by = math.sin(theta_a) + math.sin(theta_b)
    if math.hypot(bx, by) < 1e-6:
        # Degenerate 180-deg chord -> use perpendicular to AB through O
        ang_rad = ((theta_a + theta_b) / 2.0) % math.pi
        deg = round(math.degrees(ang_rad) % 180.0, 4)
    else:
        deg = _angle_mod_pi_deg(by, bx)

    return AlignmentAxisResult(
        angle_deg=deg,
        unit="degrees",
        case=4,
        status="determined",
        method="arch_bisector",
        reference_points={"O": pt_o, "A": pt_a, "B": pt_b, "C": pt_c},
    )
