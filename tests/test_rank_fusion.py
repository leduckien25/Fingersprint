"""Two-tier search: global votes (Tier 1), local votes (Tier 2), "có thì xét, không có thì thôi"."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fingerprint_extractor.matching import rank_fusion, triangle_shape_score
from fingerprint_extractor.search import FingerprintSearchEngine, JsonFeatureStore, SearchConfig


def test_rank_fusion_votes_without_weights():
    # A has the best orientation similarity, B is best on the 3 local features
    comps = {
        "orientation": np.array([0.76, 0.74, 0.69]),
        "minutiae": np.array([0.05, 0.30, 0.12]),
        "ridge_count": np.array([0.10, 0.45, 0.20]),
        "triangles": np.array([0.08, 0.40, 0.15]),
    }
    votes, score, count = rank_fusion(comps)
    assert list(votes["orientation"]) == [1.0, 0.5, 0.0] and list(votes["minutiae"]) == [0.0, 1.0, 0.5]
    assert np.allclose(score, [0.25, 0.875, 0.375]) and list(count) == [4, 4, 4]
    assert list(np.argsort(-score)) == [1, 2, 0]                         # B, C, A
    # the scale of a similarity does not matter, only the order
    v2, _, _ = rank_fusion({"x": np.array([0.1, 0.2, 0.3]) * 1000})
    assert list(v2["x"]) == [0.0, 0.5, 1.0]


def test_rank_fusion_skips_undetermined_features():
    # B has no core: its core gives no vote (not a penalty); its score is the mean of its 2 other votes
    comps = {"orientation": np.array([0.9, 0.8, 0.7]),
             "core": np.array([-5.0, np.nan, -30.0]),          # negated distances
             "pattern_class": np.array([1.0, 1.0, 0.0])}
    votes, score, count = rank_fusion(comps)
    assert np.isnan(votes["core"][1]) and list(count) == [3, 2, 3]
    assert np.isclose(score[1], (0.5 + 0.75) / 2)
    # a feature missing in the query (all NaN) or present in only one print gives no vote at all
    votes, score, count = rank_fusion({"o": np.array([0.2, 0.1]), "delta": np.array([np.nan, np.nan]),
                                       "core": np.array([np.nan, -3.0])})
    assert list(count) == [1, 1] and list(score) == [1.0, 0.0]


def test_triangle_shape_score_is_shape_only():
    t = [[5.0, 6.0, 7.0, 44.4, 57.1, 78.5, 0, 0, 1], [8.0, 9.0, 12.0, 41.6, 48.5, 89.9, 1, 0, 0]]
    assert triangle_shape_score(t, t) == 1.0
    near = [[v + 1.5 if k < 3 else v for k, v in enumerate(row)] for row in t]      # sides within 2 px
    assert triangle_shape_score(t, near) == 1.0
    far = [[v + 3.0 if k < 3 else v for k, v in enumerate(row)] for row in t]
    assert triangle_shape_score(t, far) == 0.0
    other_types = [row[:6] + [1, 1, 1] for row in t]
    assert triangle_shape_score(t, other_types) == 0.0
    assert triangle_shape_score([], t) is None
    # symmetric and never above 1, even when one print has many more triangles
    many = t + [[20.0, 21.0, 22.0, 57.0, 60.0, 63.0, 0, 0, 0], [30.0, 31.0, 33.0, 56.0, 59.0, 65.0, 1, 1, 1]]
    assert triangle_shape_score(t, many) == triangle_shape_score(many, t) == 4 / 6


def _doc(doc_id: str, angle: float, local: dict, *, cls: int = 1, core=None, axis: float | None = 70.0) -> dict:
    ang = [[(angle + 10 * np.sin(i / 3) + 8 * np.cos(j / 4)) % 180.0 for j in range(12)] for i in range(12)]
    return {"id": doc_id, "path": f"{doc_id}.BMP",
            "global_features": {"orientation_field": ang, "orientation_reliability": [[1.0] * 12 for _ in range(12)],
                                "singular_points": {"core": core, "delta": None}, "pattern_class": cls,
                                "alignment_axis": axis},
            "local_features": local}


def _local(rng: np.random.Generator, n: int = 30) -> dict:
    pts = np.c_[rng.integers(10, 86, n), rng.integers(10, 93, n), rng.integers(0, 2, n)].tolist()
    tri = []
    for _ in range(n):
        s = sorted(rng.uniform(4, 25, 3).round(3).tolist())
        tri.append(s + [60.0, 60.0, 60.0] + rng.integers(0, 2, 3).tolist())
    rc = [[i, j, int(rng.integers(0, 6))] for i in range(1, n + 1) for j in (i % n + 1, (i + 1) % n + 1)]
    return {"minutiae": pts, "triangles": tri, "ridge_counts": rc}


def _store(tmp_path: Path, docs: list[dict]) -> JsonFeatureStore:
    for d in docs:
        (tmp_path / f"{d['id']}.json").write_text(json.dumps(d), encoding="utf-8")
    return JsonFeatureStore(tmp_path)


def test_other_global_features_are_shown_not_voting(tmp_path: Path):
    rng = np.random.default_rng(5)
    query = _doc("q", 40.0, _local(rng), cls=1, core=[48, 50], axis=70.0)
    docs = [_doc("a", 41.0, _local(rng), cls=2, core=[20, 80], axis=10.0),
            *[_doc(f"o{k}", 50.0 + 7 * k, _local(rng), cls=0, core=None, axis=None) for k in range(4)]]
    store = _store(tmp_path, docs)
    for fusion in ("cosine", "tiered"):
        res = FingerprintSearchEngine(store, SearchConfig(use_clusters=False, fusion=fusion, n_candidates=5))
        top = next(c for c in res.search_features(query, with_trace=False).results if c.id == "a")
        assert top.values["pattern_class"] == 0.0 and abs(top.values["core"] - np.hypot(28, 30)) < 1e-9
        assert top.values["alignment_axis"] == 60.0 and top.values["delta"] is None
        assert not set(top.votes) & {"pattern_class", "core", "delta", "alignment_axis"}


def test_tier2_reranks_by_local_features(tmp_path: Path):
    rng = np.random.default_rng(3)
    q_local = _local(rng)
    query = _doc("q", 40.0, q_local)
    docs = [_doc("same_shape", 40.0, _local(rng)),                    # identical global features, other details
            _doc("same_finger", 43.0, json.loads(json.dumps(q_local))),   # slightly different field, same details
            *[_doc(f"other_{k}", 40.0 + 6 * (k + 1), _local(rng)) for k in range(6)]]
    store = _store(tmp_path, docs)
    res = FingerprintSearchEngine(store, SearchConfig(use_clusters=False, n_candidates=8)).search_features(query)
    top = res.results[0]
    assert top.id == "same_finger"                       # Tier 2: the local features outvote orientation
    assert set(top.votes) == {"orientation", "minutiae", "ridge_count", "triangles"} and top.n_votes == 4
    assert top.votes["orientation"] < 1.0 and top.votes["minutiae"] == 1.0 and top.tier1_rank == 2
    assert top.n_pairs >= 28 and top.values["minutiae"] > 0.85 and top.values["triangles"] == 1.0
    assert [c.score for c in res.results] == sorted((c.score for c in res.results), reverse=True)
    assert len(res.trace["tier2"]) == 8 and len(res.trace["tier1"]) == 8 and res.trace["fusion"] == "tiered"
    cos = FingerprintSearchEngine(store, SearchConfig(use_clusters=False, fusion="cosine")).search_features(query)
    assert cos.results[0].id == "same_shape"             # Tier 1 alone: orientation only
