"""Unit tests for Part 4 matching (synthetic data, no dataset or MongoDB needed)."""

from __future__ import annotations

import math

import numpy as np

from fingerprint_extractor.matching import (
    LocalMatch,
    OrientationDB,
    Transform,
    class_similarity,
    core_similarity,
    combine_scores,
    fuse,
    fuse_arrays,
    local_score,
    orientation_similarity,
    match_local,
    orientation_search,
    pair_minutiae,
    ridge_count_score,
    transform_grid,
    transform_points,
    triangle_score,
)


def _field(fn) -> dict:
    """Global-features dict whose 12x12 orientation is fn(x, y) (degrees), all blocks valid."""
    ang = [[fn(8 * j + 4, 8 * i + 4) % 180.0 for j in range(12)] for i in range(12)]
    return {
        "orientation_field": ang,
        "orientation_valid": [[True] * 12 for _ in range(12)],
        "orientation_reliability": [[1.0] * 12 for _ in range(12)],
        "pattern_class": 1,
    }


def _rotated_field(fn, phi_deg: float) -> dict:
    """Field of the same print rotated by phi about the grid centre (query view)."""
    r = math.radians(phi_deg)

    def g(x, y):  # point in query -> where it was in the stored print
        dx, dy = x - 48, y - 48
        sx = math.cos(r) * dx - math.sin(r) * dy + 48
        sy = math.sin(r) * dx + math.cos(r) * dy + 48
        return fn(sx, sy) - phi_deg

    return _field(g)


def test_transform_points_identity_and_rotation():
    p = np.array([[58.0, 48.0]])
    assert np.allclose(transform_points(p, 0, 0, 0), p)
    q = transform_points(p, 90, 0, 0)  # y axis points down -> +90 maps +x to +y
    assert np.allclose(q, [[48.0, 58.0]], atol=1e-9)


def test_orientation_search_finds_true_print_and_rotation():
    def swirl(x, y):  # loop-like singularity (index +1/2): NOT rotation-symmetric, unlike a full whorl
        return 0.5 * math.degrees(math.atan2(y - 40, x - 50)) + 90

    def lines(x, y):
        return 30.0

    def wave(x, y):
        return 60 + 40 * math.sin(x / 15)

    docs = [{"id": f"p{k}", "global_features": _field(fn)} for k, fn in enumerate((swirl, lines, wave))]
    db = OrientationDB.from_global_docs(docs)
    q = _rotated_field(swirl, 10.0)
    theta = np.radians(np.array(q["orientation_field"]))
    w = np.ones((12, 12))
    res = orientation_search(theta, w, db, transform_grid(20, 5, 8, 4))
    assert int(np.argmax(res.score)) == 0
    tr = transform_grid(20, 5, 8, 4)[int(res.transform_index[0])]
    assert abs(tr.phi - 10.0) <= 5.0   # query rotated by -10 deg -> transform back is +10 deg
    assert res.score[0] > 0.9


def test_orientation_search_ignores_background_blocks():
    q = _field(lambda x, y: 45.0)
    stored_bg = _field(lambda x, y: 45.0)
    stored_bg["orientation_valid"] = [[False] * 12 for _ in range(12)]
    db = OrientationDB.from_global_docs([{"id": "bg", "global_features": stored_bg}])
    res = orientation_search(np.radians(np.array(q["orientation_field"])), np.ones((12, 12)), db,
                             transform_grid(0, 5, 0, 4))
    assert not np.isfinite(res.score[0])  # no valid overlap -> cannot be ranked by background


def test_pairing_recovers_known_transform():
    rng = np.random.default_rng(0)
    md = np.c_[rng.uniform(10, 86, 40), rng.uniform(10, 93, 40), rng.integers(0, 2, 40)]
    true = Transform(8.0, 4.0, -6.0)
    # query = stored points moved by the inverse transform
    r = math.radians(-true.phi)
    c, s = math.cos(r), math.sin(r)
    x, y = md[:, 0] - true.tx - 48, md[:, 1] - true.ty - 48
    mq = np.c_[c * x - s * y + 48, s * x + c * y + 48, md[:, 2]]
    pairs = pair_minutiae(mq, md, true, radius=2.0)
    assert len(pairs) == 40 and all(k == v for k, v in pairs.items())

    lq = {"minutiae": mq.tolist(), "triangle_ids": [], "ridge_counts": []}
    ld = {"minutiae": md.tolist(), "triangle_ids": [], "ridge_counts": []}
    m = match_local(lq, ld, Transform(5.0, 0.0, -4.0))
    assert m.n_pairs >= 36 and m.s_minu > 0.8
    assert abs(m.transform.phi - true.phi) <= 2.0


def test_triangle_and_ridge_count_scores():
    pairs = {1: 11, 2: 12, 3: 13, 4: 14}
    assert triangle_score([[1, 2, 3], [2, 3, 4]], [[11, 12, 13], [12, 13, 99]], pairs) == 0.5
    assert triangle_score([], [[1, 2, 3]], pairs) is None
    q_rc = [[1, 2, 3], [2, 1, 3], [3, 4, 1], [1, 9, 2]]
    d_rc = [[11, 12, 4], [13, 14, 5]]
    # unique query pairs: (1,2) agree (|3-4|<=1), (3,4) disagree, (1,9) unpaired -> 1/3
    assert abs(ridge_count_score(q_rc, d_rc, pairs) - 1 / 3) < 1e-9


def test_fuse_skips_undetermined_components():
    assert abs(fuse([0.8, 0.4, None, None], (0.5, 0.5, 0.5, 0.5)) - 0.6) < 1e-12
    assert fuse([None, None, None, None], (1, 1, 1, 1)) == 0.0


def test_global_components_and_vectorised_fusion():
    s = orientation_similarity(np.array([1.0, 0.75, 0.2, -np.inf]))
    assert np.allclose(s, [1.0, 0.5, 0.0, 0.0])
    pc = class_similarity(1, np.array([1, 2, -1]))
    assert pc[0] == 1.0 and pc[1] == 0.0 and np.isnan(pc[2])
    assert np.isnan(class_similarity(None, np.array([1]))).all()
    core = core_similarity([40, 60], np.array([[40.0, 60.0], [40.0, 76.0], [np.nan, np.nan]]), sigma_px=16)
    assert abs(core[0] - 1.0) < 1e-12 and abs(core[1] - np.exp(-0.5)) < 1e-12 and np.isnan(core[2])
    # undetermined (NaN) parts are skipped and the remaining weights renormalised
    out = fuse_arrays([np.array([0.5, 0.5]), np.array([1.0, np.nan]), np.array([np.nan, np.nan])], (0.8, 0.1, 0.1))
    assert abs(out[0] - (0.8 * 0.5 + 0.1) / 0.9) < 1e-12 and abs(out[1] - 0.5) < 1e-12


def test_orientation_db_keeps_core_coordinates():
    a, b = _field(lambda x, y: 30.0), _field(lambda x, y: 30.0)
    a["singular_points"] = {"core": [44, 68], "delta": None}
    b["singular_points"] = {"core": None, "delta": None}
    db = OrientationDB.from_global_docs([{"id": "a", "global_features": a}, {"id": "b", "global_features": b}])
    assert np.allclose(db.core[0], [44, 68]) and np.isnan(db.core[1]).all()


def test_local_score_and_final_combination():
    m = LocalMatch(s_minu=0.3, s_tri=0.1, s_rc=0.2, n_pairs=10, n_query=30, n_stored=30, transform=Transform(0, 0, 0))
    assert abs(local_score(m) - (0.15 + 0.06 + 0.02)) < 1e-12
    m.s_tri = m.s_rc = None                                 # undetermined parts count as 0
    assert abs(local_score(m) - 0.15) < 1e-12
    assert abs(combine_scores(0.9, 0.2, 0.15) - (0.85 * 0.9 + 0.15 * 0.2)) < 1e-12
    assert combine_scores(0.9, None, 0.15) == 0.9           # no local features -> global only
    # local score only re-orders prints whose global scores are close
    assert combine_scores(0.950, 0.20) > combine_scores(0.955, 0.10)
    assert combine_scores(0.950, 0.20) < combine_scores(0.990, 0.05)
