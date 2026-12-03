"""Unit tests for scripts/import_mongodb.py using an in-memory MongoDB stub."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import import_mongodb  # noqa: E402


class _FakeCollection:
    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}
        self.indexes: list[tuple[list[tuple[str, int]], dict]] = []
        self.bulk_calls: list[int] = []
        self.deleted_all = False

    def delete_many(self, _filter: dict) -> None:
        self.docs.clear()
        self.deleted_all = True

    def create_index(self, keys: list[tuple[str, int]], **kwargs) -> str:
        self.indexes.append((keys, kwargs))
        return kwargs.get("name", "idx")

    def bulk_write(self, ops: list, ordered: bool = False):
        assert ordered is False
        self.bulk_calls.append(len(ops))
        matched = 0
        modified = 0
        upserted = 0
        for op in ops:
            doc_id = op._filter["id"]
            if doc_id in self.docs:
                matched += 1
                if self.docs[doc_id] != op._doc:
                    modified += 1
            else:
                upserted += 1
            self.docs[doc_id] = op._doc
        return SimpleNamespace(
            matched_count=matched,
            modified_count=modified,
            upserted_count=upserted,
        )

    def count_documents(self, _filter: dict) -> int:
        return len(self.docs)


class _FakeAdmin:
    def __init__(self) -> None:
        self.ping_count = 0

    def command(self, name: str) -> dict:
        assert name == "ping"
        self.ping_count += 1
        return {"ok": 1}


class _FakeClient:
    def __init__(self, uri: str, serverSelectionTimeoutMS: int = 5000) -> None:
        self.uri = uri
        self.timeout_ms = serverSelectionTimeoutMS
        self.admin = _FakeAdmin()
        self.collections: dict[tuple[str, str], _FakeCollection] = {}
        self.closed = False

    def __getitem__(self, db_name: str):
        client = self

        class _FakeDB:
            def __getitem__(self, coll_name: str) -> _FakeCollection:
                key = (db_name, coll_name)
                if key not in client.collections:
                    client.collections[key] = _FakeCollection()
                return client.collections[key]

        return _FakeDB()

    def close(self) -> None:
        self.closed = True


def _write_sample_json(directory: Path, doc_id: str) -> None:
    payload = {
        "global_features": {
            "orientation_field": [],
            "singular_points": {"core": None, "delta": None},
            "pattern_class": 0,
            "alignment_axis": 90.0,
        },
        "local_features": {"minutiae": [], "triangles": [], "ridge_counts": []},
    }
    (directory / f"{doc_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_resolve_uri_and_masking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".env").write_text('MONGODB_URI="mongodb+srv://alice:secret@cluster.example.net/"\n', encoding="utf-8")
    monkeypatch.delenv("MONGODB_URI", raising=False)

    assert import_mongodb._resolve_uri(None, tmp_path) == "mongodb+srv://alice:secret@cluster.example.net/"
    monkeypatch.setenv("MONGODB_URI", "mongodb://bob:pw@localhost:27017")
    assert import_mongodb._resolve_uri(None, tmp_path) == "mongodb://bob:pw@localhost:27017"
    assert import_mongodb._resolve_uri("mongodb://override:27017", tmp_path) == "mongodb://override:27017"
    assert import_mongodb._mask_uri("mongodb://bob:pw@localhost:27017") == "mongodb://bob:***@localhost:27017"


def test_import_documents_dry_run_and_batch_upsert(tmp_path: Path):
    for idx in range(1, 4):
        _write_sample_json(tmp_path, f"sample_{idx}")

    dry = import_mongodb.import_documents(
        input_dir=tmp_path,
        uri="mongodb://localhost:27017",
        db_name="fingerprint_db",
        collection_name="fingerprints",
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["total_documents"] == 3
    assert dry["upserted_count"] == 0

    created_clients: list[_FakeClient] = []

    def factory(uri: str, serverSelectionTimeoutMS: int = 5000) -> _FakeClient:
        client = _FakeClient(uri, serverSelectionTimeoutMS=serverSelectionTimeoutMS)
        created_clients.append(client)
        return client

    res = import_mongodb.import_documents(
        input_dir=tmp_path,
        uri="mongodb://user:pass@localhost:27017",
        db_name="fingerprint_db",
        collection_name="fingerprints",
        batch_size=2,
        drop=True,
        client_factory=factory,
    )
    assert res["uri"] == "mongodb://user:***@localhost:27017"
    assert res["total_documents"] == 3
    assert res["upserted_count"] == 3
    assert res["collection_count"] == 3
    assert res["indexes"] == ["idx_id_unique", "idx_pattern_class"]

    client = created_clients[0]
    assert client.closed is True
    assert client.admin.ping_count == 1
    coll = client.collections[("fingerprint_db", "fingerprints")]
    assert coll.deleted_all is True
    assert coll.bulk_calls == [2, 1]
    assert coll.docs["sample_1"]["url"] == (
        "https://cdn.jsdelivr.net/gh/leduckien25/SOCOFing_Filtered_3000@main/sample_1.BMP"
    )


def test_load_documents_rejects_missing_required_keys(tmp_path: Path):
    (tmp_path / "bad.json").write_text('{"id": "only_id"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required keys"):
        import_mongodb._load_documents(tmp_path)
