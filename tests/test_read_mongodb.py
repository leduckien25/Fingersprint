"""Unit tests for the simplified scripts/read_mongodb.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import read_mongodb  # noqa: E402


class _FakeCursor(list):
    def limit(self, n: int) -> "_FakeCursor":
        return _FakeCursor(self[:n])


class _FakeCollection:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def find(self, query: dict[str, Any], projection: dict[str, int] | None = None) -> _FakeCursor:
        out = []
        for doc in self._docs:
            if query and doc.get("id") != query.get("id"):
                continue
            item = dict(doc)
            if projection and projection.get("_id") == 0:
                item.pop("_id", None)
            out.append(item)
        return _FakeCursor(out)


class _FakeClient:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def __getitem__(self, _db: str):
        coll = _FakeCollection(self._docs)
        return type("_DB", (), {"__getitem__": lambda _self, _c: coll})()


def test_get_uri_and_read_docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".env").write_text('MONGODB_URI="mongodb://env-host:27017"\n', encoding="utf-8")
    monkeypatch.setattr(read_mongodb, "ROOT_DIR", tmp_path)
    monkeypatch.delenv("MONGODB_URI", raising=False)
    assert read_mongodb.get_uri(None) == "mongodb://env-host:27017"
    assert read_mongodb.get_uri("mongodb://cli-host:27017") == "mongodb://cli-host:27017"

    sample = [
        {"_id": "oid1", "id": "doc_1", "global_features": {}},
        {"_id": "oid2", "id": "doc_2", "global_features": {}},
    ]
    monkeypatch.setattr(
        read_mongodb,
        "MongoClient",
        lambda _uri, serverSelectionTimeoutMS=5000: _FakeClient(sample),
    )

    all_docs = read_mongodb.read_docs("mongodb://localhost:27017", limit=1)
    assert all_docs == [{"id": "doc_1", "global_features": {}}]

    one_doc = read_mongodb.read_docs("mongodb://localhost:27017", doc_id="doc_2")
    assert one_doc == [{"id": "doc_2", "global_features": {}}]
