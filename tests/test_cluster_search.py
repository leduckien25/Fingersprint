"""Search = cosine similarity of orientation vectors inside the nearest clusters (Lecture 7), synthetic data."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from fingerprint_extractor.clustering import fit_clusters, orientation_vector
from fingerprint_extractor.search import (
    FingerprintSearchEngine,
    JsonFeatureStore,
    MongoFeatureStore,
    SearchConfig,
)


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


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def sort(self, key: str, direction: int) -> "_FakeCursor":
        self._rows.sort(key=lambda r: r.get(key, ""), reverse=(direction < 0))
        return self

    def __iter__(self):
        return iter(self._rows)


class _FakeCollection:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self.find_calls: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
        self.find_one_calls: list[dict[str, Any]] = []
        self.aggregate_calls: list[list[dict[str, Any]]] = []

    def find_one(self, flt: dict[str, Any], proj: dict[str, Any] | None = None) -> dict[str, Any] | None:
        self.find_one_calls.append(flt)
        for doc in self._docs:
            if all(doc.get(k) == v for k, v in flt.items()):
                if proj and proj.get("_id") == 0:
                    return {k: v for k, v in doc.items() if k != "_id"}
                return dict(doc)
        return None

    def aggregate(self, pipeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.aggregate_calls.append(pipeline)
        counts: dict[Any, int] = {}
        for doc in self._docs:
            cid = doc.get("cluster_id")
            counts[cid] = counts.get(cid, 0) + 1
        return [{"_id": cid, "count": cnt} for cid, cnt in counts.items()]

    def find(self, flt: dict[str, Any], proj: dict[str, Any] | None = None) -> _FakeCursor:
        self.find_calls.append((flt, proj))
        matched: list[dict[str, Any]] = []
        for doc in self._docs:
            ok = True
            for k, v in flt.items():
                if isinstance(v, dict) and "$in" in v:
                    if doc.get(k) not in v["$in"]:
                        ok = False
                        break
                elif doc.get(k) != v:
                    ok = False
                    break
            if ok:
                if proj:
                    row = {}
                    for pk, include in proj.items():
                        if include == 1 and pk in doc:
                            row[pk] = doc[pk]
                    matched.append(row)
                else:
                    matched.append(dict(doc))
        return _FakeCursor(matched)

    def count_documents(self, _flt: dict[str, Any]) -> int:
        return len(self._docs)


class _FakeMongoClient:
    def __init__(self, uri: str, fp_docs: list[dict[str, Any]], meta_docs: list[dict[str, Any]], **_kw: Any) -> None:
        self.uri = uri
        self.fp = _FakeCollection(fp_docs)
        self.meta = _FakeCollection(meta_docs)
        self.closed = False

    def __getitem__(self, _db_name: str) -> Any:
        client = self

        class _DB:
            def __getitem__(self, coll: str) -> _FakeCollection:
                return client.meta if coll == "cluster_meta" else client.fp

        return _DB()

    def close(self) -> None:
        self.closed = True


def test_mongo_feature_store_queries_clusters_directly_without_full_load():
    docs = [_doc(f"a_{i}", 20.0, 2.0 + i) for i in range(6)] + [_doc(f"b_{i}", 110.0, 2.0 + i) for i in range(6)]
    model, labels, _ = fit_clusters(docs, k=2, method="orientation", pca_dims=4, n_init=4, seed=1)
    stored_docs = [{**d, "cluster_id": int(cid)} for d, cid in zip(docs, labels)]
    meta_docs = [{"_id": "kmeans_model", **model.to_dict()}]

    created: list[_FakeMongoClient] = []

    def factory(uri: str, **kw: Any) -> _FakeMongoClient:
        c = _FakeMongoClient(uri, stored_docs, meta_docs, **kw)
        created.append(c)
        return c

    store = MongoFeatureStore("mongodb://stub:27017", client_factory=factory)
    eng = FingerprintSearchEngine(store, SearchConfig(n_probe=1, top_k=3, fusion="tiered"))

    client = created[0]
    assert eng.direct_cluster_query is True
    assert len(eng) == 12
    # Startup must NOT pull the entire fingerprints collection via find({})
    assert len(client.meta.find_one_calls) == 1
    assert len(client.fp.aggregate_calls) == 1
    assert len(client.fp.find_calls) == 0

    res = eng.search_features(docs[0], with_trace=True)
    assert res.clusters is not None
    assert len(res.clusters["probed"]) == 1
    assert res.clusters["n_searched"] == 6
    assert res.clusters["n_total"] == 12
    assert res.results[0].id == "a_0"

    # Exactly 2 MongoDB queries at search time: Tier 1 cluster_id $in, then Tier 2 id $in
    assert len(client.fp.find_calls) == 2
    tier1_filter, _ = client.fp.find_calls[0]
    tier2_filter, tier2_proj = client.fp.find_calls[1]
    assert tier1_filter == {"cluster_id": {"$in": res.clusters["probed"]}}
    assert "id" in tier2_filter and "$in" in tier2_filter["id"]
    assert tier2_proj == {"_id": 0, "id": 1, "local_features": 1}

    store.close()
    assert client.closed is True


def test_mongo_feature_store_fallback_and_null_reliability_safety():
    docs = [_doc(f"a_{i}", 20.0, 2.0 + i) for i in range(4)] + [_doc(f"b_{i}", 110.0, 2.0 + i) for i in range(4)]
    model, labels, _ = fit_clusters(docs, k=2, method="orientation", pca_dims=4, n_init=4, seed=1)
    stored_docs = [{**d, "cluster_id": int(cid)} for d, cid in zip(docs, labels)]
    stored_docs[-1]["cluster_id"] = None  # Simulate 1 newly imported print without cluster_id
    stored_docs[0]["global_features"]["orientation_reliability"] = None

    meta_docs = [{"_id": "kmeans_model", **model.to_dict()}]
    created: list[_FakeMongoClient] = []

    def factory(uri: str, **kw: Any) -> _FakeMongoClient:
        c = _FakeMongoClient(uri, stored_docs, meta_docs, **kw)
        created.append(c)
        return c

    store = MongoFeatureStore("mongodb://stub:27017", client_factory=factory)
    eng = FingerprintSearchEngine(store, SearchConfig(n_probe=1, top_k=3, fusion="tiered"))
    assert eng.direct_cluster_query is False
    assert eng.cluster_model is None
    assert "chưa được gán cụm" in eng.cluster_note
    # Fallback executed full global find({})
    assert created[0].fp.find_calls[0][0] == {}

    res = eng.search_features(stored_docs[0], with_trace=True)
    assert res.clusters is None
    assert res.results[0].id == "a_0"
    store.close()

