"""Typed data models and JSON serialization helpers for extracted features."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Point2D:
    x: float
    y: float


@dataclass(slots=True)
class SingularPoint:
    x: int
    y: int
    block_row: int
    block_col: int
    poincare_index: float


@dataclass(slots=True)
class MinutiaPoint:
    id: int
    x: int
    y: int
    type: int  # 0 = ridge ending, 1 = ridge bifurcation
    type_name: str  # "ending" or "bifurcation"


@dataclass(slots=True)
class MinutiaTriangle:
    anchor_id: int
    point_ids: list[int]
    sides_px: list[float]
    angles_deg: list[float]
    types: list[int]
    vector_9: list[float | int]


@dataclass(slots=True)
class RidgeCountEntry:
    from_id: int
    to_id: int
    ridge_count: int | None
    status: str  # "determined" or "undetermined"


@dataclass(slots=True)
class OrientationFieldResult:
    block_size: int
    rows: int
    cols: int
    unit: str
    range: str
    angles_deg: list[list[float]]
    reliability: list[list[float]]
    valid_mask: list[list[bool]]


@dataclass(slots=True)
class SingularPointsResult:
    core: SingularPoint | None
    delta: SingularPoint | None
    cores: list[SingularPoint]
    deltas: list[SingularPoint]
    core_status: str
    delta_status: str


@dataclass(slots=True)
class PatternClassResult:
    code: int | None  # 0 = Arch, 1 = Loop, 2 = Whorl
    label: str  # "arch", "loop", "whorl", "undetermined"
    label_vi: str
    status: str


@dataclass(slots=True)
class AlignmentAxisResult:
    angle_deg: float | None
    unit: str
    case: int | None
    status: str
    method: str = "undetermined"
    reference_points: dict[str, Point2D] = field(default_factory=dict)


@dataclass(slots=True)
class MinutiaeResult:
    count: int
    ending_count: int
    bifurcation_count: int
    points: list[MinutiaPoint]


@dataclass(slots=True)
class TrianglesResult:
    k: int
    count: int
    items: list[MinutiaTriangle]


@dataclass(slots=True)
class RidgeCountsResult:
    mode: str
    k_neighbors: int
    count: int
    items: list[RidgeCountEntry]


@dataclass(slots=True)
class GlobalFeatures:
    orientation_field: OrientationFieldResult
    singular_points: SingularPointsResult
    pattern_class: PatternClassResult
    alignment_axis: AlignmentAxisResult


@dataclass(slots=True)
class LocalFeatures:
    minutiae: MinutiaeResult
    triangles: TrianglesResult
    ridge_counts: RidgeCountsResult


@dataclass(slots=True)
class FingerprintFeatures:
    global_features: GlobalFeatures
    local_features: LocalFeatures
    is_extractable: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert extracted features into the exact Kết quả đầu ra JSON from CSDLDPT03."""
        ori = self.global_features.orientation_field
        sp = self.global_features.singular_points
        pat = self.global_features.pattern_class
        align = self.global_features.alignment_axis
        loc = self.local_features

        return {
            "global_features": {
                "orientation_field": ori.angles_deg,
                # Ô nền / ô mờ (False) không được đem so khi tìm kiếm; độ tin cậy dùng làm trọng số.
                "orientation_valid": ori.valid_mask,
                "orientation_reliability": ori.reliability,
                "singular_points": {
                    "core": [sp.core.x, sp.core.y] if sp.core is not None else None,
                    "delta": [sp.delta.x, sp.delta.y] if sp.delta is not None else None,
                },
                "pattern_class": pat.code,
                "alignment_axis": align.angle_deg,
            },
            "local_features": {
                "minutiae": [
                    [m.x, m.y, m.type]
                    for m in loc.minutiae.points
                ],
                "triangles": [
                    t.vector_9
                    for t in loc.triangles.items
                ],
                # Mã minutiae (1-based) của 3 đỉnh, cùng thứ tự với vector_9:
                # triangle_ids[k][m] là đỉnh đối diện cạnh d(m+1) -> dùng để căn chỉnh 2 ảnh khi so khớp.
                "triangle_ids": [
                    t.point_ids
                    for t in loc.triangles.items
                ],
                "ridge_counts": [
                    [r.from_id, r.to_id, r.ridge_count]
                    for r in loc.ridge_counts.items
                ],
            },
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize extracted features as a strict RFC 8259 JSON string."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
            allow_nan=False,
        )
