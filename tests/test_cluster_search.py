"""Search = cosine similarity of orientation vectors inside the nearest clusters (Lecture 7), synthetic data."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from fingerprint_extractor.clustering import fit_clusters, orientation_vector
from fingerprint_extractor.search import FingerprintSearchEngine, JsonFeatureStore, SearchConfig


def _doc(doc_id: str, angle: float, jitter: float) -> dict:
    ang = [[(angle + jitter * np.sin(i + j)) % 180.0 for j in range(12)] for i in range(12)]
    return {
        "id": doc_id,
        "path": f"{doc_id}.BMP",
        "global_features": {
            "orientation_field": ang,
            "orientation_reliability": [[1.0] * 12 for _ in range(12)],
            "singular_points": {"core": None, "delta": None},
            "pattern_class": 0,
            "alignment_axis": None,
        },
        "local_features": {"minutiae": [], "triangles": [], "ridge_counts": []},
    }


def _write_dataset(root: Path, method: str) -> list[dict]:
    docs = [_doc(f"a_{i}", 20.0, 2.0 + i) for i in range(6)] + [_doc(f"b_{i}", 110.0, 2.0 + i) for i in range(6)]
    for d in docs:
        (root / f"{d['id']}.json").write_text(json.dumps(d), encoding="utf-8")
    model, labels, _ = fit_clusters(docs, k=2, method=method, pca_dims=4, n_init=4, seed=1)
    out = root / "clustering"
    model.save(out / "cluster_model.json")
    (out / "cluster_assignments.json").write_text(
        json.dumps([{"id": d["id"], "cluster_id": c} for d, c in zip(docs, labels)]), encoding="utf-8")
    return docs


def test_orientation_vector_is_unit_length_and_ignores_background():
    d = _doc("x", 30.0, 0.0)
    v = orientation_vector(d)
    assert v.shape == (288,) and abs(np.linalg.norm(v) - 1.0) < 1e-9
    d2 = json.loads(json.dumps(d))
    d2["global_features"]["orientation_reliability"][0][0] = 0.0  # background block (r = 0): its angle must not count
    d2["global_features"]["orientation_field"][0][0] = 99.0
    d3 = json.loads(json.dumps(d2))
    d3["global_features"]["orientation_field"][0][0] = 5.0
    assert np.allclose(orientation_vector(d2), orientation_vector(d3))


def test_cosine_is_reliability_weighted_agreement_of_ridge_directions():
    a, b = _doc("a", 20.0, 3.0), _doc("b", 50.0, 1.0)
    sim = float(orientation_vector(a) @ orientation_vector(b))
    ta = np.radians(np.array(a["global_features"]["orientation_field"]))
    tb = np.radians(np.array(b["global_features"]["orientation_field"]))
    expected = np.mean(np.cos(2 * (ta - tb)))                    # all r = 1 -> mean cos(2Δθ)
    assert abs(sim - expected) < 1e-9
    # most similar = least different: |q - d|^2 = 2 - 2 sim for unit vectors
    va, vb = orientation_vector(a), orientation_vector(b)
    assert math.isclose(float(np.sum((va - vb) ** 2)), 2 - 2 * sim, abs_tol=1e-9)


def test_search_probes_nearest_cluster_and_ranks_by_cosine(tmp_path: Path):
    docs = _write_dataset(tmp_path, "orientation")
    eng = FingerprintSearchEngine(JsonFeatureStore(tmp_path), SearchConfig(n_probe=1, top_k=3, fusion="cosine"))
    assert eng.cluster_model is not None and eng.cluster_model.k == 2
    res = eng.search_features(docs[0], with_trace=True)
    assert res.clusters is not None and len(res.clusters["probed"]) == 1
    assert res.clusters["n_searched"] == 6                      # only the query's cluster was compared
    assert res.results[0].id == "a_0" and abs(res.results[0].score - 1.0) < 1e-9   # itself: sim = 1
    assert all(c.id.startswith("a_") for c in res.results)
    assert [c.score for c in res.results] == sorted((c.score for c in res.results), reverse=True)

    full = FingerprintSearchEngine(JsonFeatureStore(tmp_path), SearchConfig(use_clusters=False, top_k=3, fusion="cosine"))
    res_full = full.search_features(docs[0], with_trace=False)
    assert res_full.clusters is None
    assert [c.id for c in res_full.results] == [c.id for c in res.results]


def test_search_falls_back_to_whole_database_without_orientation_model(tmp_path: Path):
    docs = _write_dataset(tmp_path, "mixed")
    eng = FingerprintSearchEngine(JsonFeatureStore(tmp_path), SearchConfig(top_k=3))
    assert eng.cluster_model is None and "mixed" in eng.cluster_note
    res = eng.search_features(docs[7], with_trace=False)
    assert res.clusters is None and res.results[0].id == "b_1"
