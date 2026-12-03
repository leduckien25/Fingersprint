"""Unit tests for fingerprint_extractor.clustering and scripts/cluster_dataset.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fingerprint_extractor.clustering import (  # noqa: E402
    ClusterModel,
    compute_silhouette_score,
    extract_raw_feature_blocks,
    fit_clusters,
    predict_clusters,
)
from scripts import cluster_dataset as cluster_script  # noqa: E402


def _make_record(
    *,
    angle_deg: float,
    pattern_class: int | None,
    core: list[int] | None,
    delta: list[int] | None,
    alignment_axis: float | None,
    n_minutiae: int,
    min_type: int,
    ridge_val: int,
    tri_side: float,
) -> dict[str, Any]:
    ori = [[round(angle_deg, 2) for _ in range(12)] for _ in range(12)]
    minutiae = [[10 + i, 20 + i, min_type] for i in range(n_minutiae)]
    triangles = [
        [tri_side, tri_side + 2.0, tri_side + 4.0, 45.0, 60.0, 75.0, min_type, min_type, min_type]
        for _ in range(max(1, n_minutiae))
    ]
    ridge_counts = [[i, i + 1, ridge_val] for i in range(max(1, n_minutiae))]
    return {
        "global_features": {
            "orientation_field": ori,
            "singular_points": {"core": core, "delta": delta},
            "pattern_class": pattern_class,
            "alignment_axis": alignment_axis,
        },
        "local_features": {
            "minutiae": minutiae,
            "triangles": triangles,
            "ridge_counts": ridge_counts,
        },
    }


def _make_three_cluster_dataset() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Group A: pattern 0 (Arch), no singular points, ~10 deg field, low minutiae & low ridge count
    for i in range(6):
        records.append(
            _make_record(
                angle_deg=10.0 + i * 0.5,
                pattern_class=0,
                core=None,
                delta=None,
                alignment_axis=None,
                n_minutiae=12 + i,
                min_type=0,
                ridge_val=1,
                tri_side=6.0 + i * 0.1,
            )
        )
    # Group B: pattern 1 (Loop), core + delta, ~65 deg field, medium minutiae
    for i in range(6):
        records.append(
            _make_record(
                angle_deg=65.0 + i * 0.5,
                pattern_class=1,
                core=[48, 50],
                delta=[60, 82],
                alignment_axis=72.0,
                n_minutiae=35 + i,
                min_type=1,
                ridge_val=4,
                tri_side=14.0 + i * 0.2,
            )
        )
    # Group C: pattern 2 (Whorl), core + delta near center, ~135 deg field, dense minutiae
    for i in range(6):
        records.append(
            _make_record(
                angle_deg=135.0 + i * 0.5,
                pattern_class=2,
                core=[46, 48],
                delta=[22, 86],
                alignment_axis=40.0,
                n_minutiae=62 + i,
                min_type=0,
                ridge_val=8,
                tri_side=22.0 + i * 0.2,
            )
        )
    return records


def test_extract_raw_feature_blocks_supports_both_schemas() -> None:
    pure_doc = _make_record(
        angle_deg=45.0,
        pattern_class=1,
        core=[48, 50],
        delta=[60, 80],
        alignment_axis=90.0,
        n_minutiae=4,
        min_type=0,
        ridge_val=3,
        tri_side=8.0,
    )
    gf = pure_doc["global_features"]
    lf = pure_doc["local_features"]
    legacy_doc = {
        "id": "sample_legacy",
        "url": "Fingerprint_Req1_1050/sample_legacy.BMP",
        "global_features": {
            "orientation_field": {"angles_deg": gf["orientation_field"]},
            "singular_points": {
                "core": {"x": 48, "y": 50},
                "delta": {"x": 60, "y": 80},
            },
            "pattern_class": {"code": 1, "status": "determined"},
            "alignment_axis": {"angle_deg": 90.0},
        },
        "local_features": {
            "minutiae": {"points": [{"x": x, "y": y, "type": t} for x, y, t in lf["minutiae"]]},
            "triangles": {"items": [{"vector_9": tri} for tri in lf["triangles"]]},
            "ridge_counts": {"items": [{"ridge_count": rc[2]} for rc in lf["ridge_counts"]]},
        },
    }

    o1, g1, l1 = extract_raw_feature_blocks(pure_doc)
    o2, g2, l2 = extract_raw_feature_blocks(legacy_doc)
    assert o1.shape == (288,)
    assert g1.shape == (10,)
    assert l1.shape == (19,)
    assert np.allclose(o1, o2)
    assert np.allclose(g1, g2)
    assert np.allclose(l1, l2)


def test_extract_raw_feature_blocks_handles_missing_null_values() -> None:
    empty_doc = {
        "global_features": {
            "orientation_field": [],
            "singular_points": {"core": None, "delta": None},
            "pattern_class": None,
            "alignment_axis": None,
        },
        "local_features": {
            "minutiae": [],
            "triangles": [],
            "ridge_counts": [],
        },
    }
    ori, glob, loc = extract_raw_feature_blocks(empty_doc)
    assert ori.shape == (288,)
    assert glob.shape == (10,)
    assert loc.shape == (19,)
    assert np.all(np.isfinite(ori))
    assert np.all(np.isfinite(glob))
    assert np.all(np.isfinite(loc))


def test_fit_clusters_fixed_k_and_model_roundtrip(tmp_path: Path) -> None:
    records = _make_three_cluster_dataset()
    model, labels, sweep = fit_clusters(records, k=3, pca_dims=8, n_init=8, seed=7)

    assert model.k == 3
    assert len(labels) == 18
    assert len(sweep) == 1
    assert model.silhouette_score > 0.3

    # Each synthetic group stays coherent in its own cluster
    group_a = set(labels[0:6])
    group_b = set(labels[6:12])
    group_c = set(labels[12:18])
    assert len(group_a) == 1
    assert len(group_b) == 1
    assert len(group_c) == 1
    assert len(group_a | group_b | group_c) == 3

    model_path = tmp_path / "cluster_model.json"
    model.save(model_path)
    loaded = ClusterModel.load(model_path)
    assert loaded.to_dict() == model.to_dict()

    preds = predict_clusters(records[7], loaded, top_m=2)
    assert len(preds) == 2
    assert preds[0][0] == labels[7]
    assert preds[0][1] <= preds[1][1]


def test_fit_clusters_auto_k_sweep() -> None:
    records = _make_three_cluster_dataset()
    model, labels, sweep = fit_clusters(records, k=None, k_min=2, k_max=5, pca_dims=8, n_init=8, seed=42)

    assert [row["k"] for row in sweep] == [2, 3, 4, 5]
    assert model.k == 3
    assert len(set(labels)) == 3
    assert model.silhouette_score == max(row["silhouette_score"] for row in sweep)


def test_compute_silhouette_score_edge_case() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0]])
    assert compute_silhouette_score(X, np.array([0, 0, 0])) == 0.0


class _FakeCollection:
    def __init__(self) -> None:
        self.indexes: list[tuple[list[tuple[str, int]], dict[str, Any]]] = []
        self.bulk_calls: list[int] = []
        self.updated_clusters: dict[str, int] = {}
        self.replaced_meta: dict[str, Any] | None = None

    def create_index(self, keys: list[tuple[str, int]], **kwargs: Any) -> str:
        self.indexes.append((keys, kwargs))
        return kwargs.get("name", "idx")

    def bulk_write(self, ops: list[Any], ordered: bool = False) -> SimpleNamespace:
        assert ordered is False
        self.bulk_calls.append(len(ops))
        for op in ops:
            doc_id = str(op._filter["id"])
            cid = int(op._doc["$set"]["cluster_id"])
            self.updated_clusters[doc_id] = cid
        return SimpleNamespace(matched_count=len(ops), modified_count=len(ops))

    def replace_one(self, filter_doc: dict[str, Any], replacement: dict[str, Any], upsert: bool = False) -> None:
        assert upsert is True
        assert filter_doc["_id"] == "kmeans_model"
        self.replaced_meta = replacement


class _FakeClient:
    def __init__(self, uri: str, serverSelectionTimeoutMS: int = 5000) -> None:
        self.uri = uri
        self.admin = SimpleNamespace(command=lambda name: {"ok": 1})
        self.collections: dict[tuple[str, str], _FakeCollection] = {}

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def __getitem__(self, db_name: str) -> Any:
        client = self

        class _FakeDB:
            def __getitem__(self, coll_name: str) -> _FakeCollection:
                key = (db_name, coll_name)
                if key not in client.collections:
                    client.collections[key] = _FakeCollection()
                return client.collections[key]

        return _FakeDB()


def test_cluster_dataset_json_and_mongodb_stub(tmp_path: Path) -> None:
    json_dir = tmp_path / "jsons"
    json_dir.mkdir()
    out_dir = tmp_path / "clustering_out"

    for i in range(4):
        doc = _make_record(
            angle_deg=15.0,
            pattern_class=0,
            core=None,
            delta=None,
            alignment_axis=None,
            n_minutiae=15,
            min_type=0,
            ridge_val=2,
            tri_side=7.0,
        )
        doc["id"] = f"arch_{i}"
        (json_dir / f"arch_{i}.json").write_text(json.dumps(doc), encoding="utf-8")

    for i in range(4):
        doc = _make_record(
            angle_deg=130.0,
            pattern_class=2,
            core=[48, 50],
            delta=[25, 84],
            alignment_axis=45.0,
            n_minutiae=60,
            min_type=1,
            ridge_val=7,
            tri_side=20.0,
        )
        doc["id"] = f"whorl_{i}"
        (json_dir / f"whorl_{i}.json").write_text(json.dumps(doc), encoding="utf-8")

    fake_clients: list[_FakeClient] = []

    def _factory(uri: str, serverSelectionTimeoutMS: int = 5000) -> _FakeClient:
        client = _FakeClient(uri, serverSelectionTimeoutMS=serverSelectionTimeoutMS)
        fake_clients.append(client)
        return client

    summary = cluster_script.cluster_dataset(
        source="json",
        input_dir=json_dir,
        out_dir=out_dir,
        k=2,
        pca_dims=4,
        save_to_mongodb=True,
        uri="mongodb://stub:27017",
        batch_size=3,
        client_factory=_factory,
    )

    assert summary["total_records"] == 8
    assert summary["selected_k"] == 2
    assert (out_dir / "cluster_model.json").is_file()
    assert (out_dir / "cluster_assignments.json").is_file()

    assignments = json.loads((out_dir / "cluster_assignments.json").read_text(encoding="utf-8"))
    assert len(assignments) == 8
    arch_clusters = {item["cluster_id"] for item in assignments if item["id"].startswith("arch_")}
    whorl_clusters = {item["cluster_id"] for item in assignments if item["id"].startswith("whorl_")}
    assert len(arch_clusters) == 1
    assert len(whorl_clusters) == 1
    assert arch_clusters != whorl_clusters

    assert len(fake_clients) == 1
    fp_coll = fake_clients[0].collections[("fingerprint_db", "fingerprints")]
    meta_coll = fake_clients[0].collections[("fingerprint_db", "cluster_meta")]
    assert fp_coll.indexes[0][1]["name"] == "idx_cluster_id"
    assert fp_coll.bulk_calls == [3, 3, 2]
    assert len(fp_coll.updated_clusters) == 8
    assert meta_coll.replaced_meta is not None
    assert meta_coll.replaced_meta["k"] == 2

    # Verify --source existing uploads precomputed clustering files without re-clustering
    existing_clients: list[_FakeClient] = []

    def _existing_factory(uri: str, serverSelectionTimeoutMS: int = 10000) -> _FakeClient:
        client = _FakeClient(uri, serverSelectionTimeoutMS=serverSelectionTimeoutMS)
        existing_clients.append(client)
        return client

    existing_summary = cluster_script.cluster_dataset(
        source="existing",
        out_dir=out_dir,
        save_to_mongodb=True,
        uri="mongodb://stub:27017",
        batch_size=5,
        client_factory=_existing_factory,
    )
    assert existing_summary["source"] == "existing"
    assert existing_summary["total_records"] == 8
    assert existing_summary["k_sweep"] == []
    assert len(existing_clients) == 1
    assert existing_clients[0].collections[("fingerprint_db", "fingerprints")].bulk_calls == [5, 3]


def test_cluster_dataset_preflight_ping_runs_before_fit(tmp_path: Path) -> None:
    class _FailingAdmin:
        def command(self, name: str) -> dict[str, Any]:
            assert name == "ping"
            raise RuntimeError("SSL handshake failed: [SSL: TLSV1_ALERT_INTERNAL_ERROR]")

    class _FailingClient:
        def __init__(self, uri: str, serverSelectionTimeoutMS: int = 10000) -> None:
            self.admin = _FailingAdmin()

        def __enter__(self) -> "_FailingClient":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    missing_dir = tmp_path / "does_not_exist"
    try:
        cluster_script.cluster_dataset(
            source="json",
            input_dir=missing_dir,
            out_dir=tmp_path / "out",
            save_to_mongodb=True,
            uri="mongodb://stub:27017",
            client_factory=_FailingClient,
        )
        raise AssertionError("Expected RuntimeError from pre-flight ping before FileNotFoundError")
    except RuntimeError as exc:
        assert "TLSV1_ALERT_INTERNAL_ERROR" in str(exc)
        hint = cluster_script._format_mongo_error_hint(exc)
        assert "Network Access" in hint

