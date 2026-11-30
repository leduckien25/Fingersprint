"""Section 2.1.c: Fingerprint pattern classification (Arch=0, Loop=1, Whorl=2)."""

from __future__ import annotations

from .config import ExtractionConfig
from .models import PatternClassResult
from .singular_points import SingularPointsData

_PATTERN_LABELS = {
    0: ("arch", "Vân cung"),
    1: ("loop", "Vân quai"),
    2: ("whorl", "Vân xoáy"),
}


def classify_pattern(
    singular_data: SingularPointsData,
    is_extractable: bool,
    config: ExtractionConfig | None = None,
) -> PatternClassResult:
    """Classify fingerprint into Arch (0), Loop (1), Whorl (2), or undetermined.

    Rules from Section 2.1.c:
    - Whorl (2): Core != NULL with closed-loop Poincaré index +1 (either at R=1 or R=2 loop,
      or >= 2 distinct core singularities inside the print).
    - Loop (1): Core != NULL with Poincaré index +1/2 (with Delta present, or partial print
      where Delta falls outside the 96x103 frame).
    - Arch (0): Core == NULL and Delta == NULL (Poincaré index = 0 across the print).
    """
    cfg = config or ExtractionConfig()
    if not is_extractable:
        return PatternClassResult(
            code=None,
            label="undetermined",
            label_vi="Chưa xác định",
            status="undetermined",
        )

    sp = singular_data.result
    tol = cfg.poincare_tolerance

    if sp.core is not None:
        has_whorl_r1 = any(abs(c.poincare_index - 1.0) <= tol for c in sp.cores)
        has_whorl_r2 = any(abs(r2 - 1.0) <= tol + 0.05 for r2 in singular_data.core_r2_indices)
        has_two_cores = len(sp.cores) >= 2

        if has_whorl_r1 or has_whorl_r2 or has_two_cores:
            code = 2
        else:
            code = 1
        label, label_vi = _PATTERN_LABELS[code]
        return PatternClassResult(code=code, label=label, label_vi=label_vi, status="determined")

    # Core is NULL
    if sp.delta is None:
        code = 0
        label, label_vi = _PATTERN_LABELS[code]
        return PatternClassResult(code=code, label=label, label_vi=label_vi, status="determined")

    # Rare edge case: Delta visible inside frame while Core lies below/outside crop
    # (Section 2.1.d Case 3 handles this geometry; classify as loop if delta exists and core cropped out,
    # or arch if delta is solitary noise? Actually a delta implies non-arch ridge divergence -> loop).
    code = 1
    label, label_vi = _PATTERN_LABELS[code]
    return PatternClassResult(code=code, label=label, label_vi=label_vi, status="determined")
