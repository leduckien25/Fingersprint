"""Simple script to read fingerprint documents from MongoDB."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from pymongo import MongoClient

ROOT_DIR = Path(__file__).resolve().parent.parent


def get_uri(cli_uri: str | None = None) -> str:
    """Resolve MongoDB URI from --uri, MONGODB_URI env, .env, or localhost."""
    if cli_uri:
        return cli_uri
    if os.environ.get("MONGODB_URI"):
        return os.environ["MONGODB_URI"]
    env_file = ROOT_DIR / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("MONGODB_URI="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "mongodb://localhost:27017"


def read_docs(
    uri: str,
    db_name: str = "fingerprint_db",
    collection_name: str = "fingerprints",
    doc_id: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Read documents from MongoDB (optionally filtered by id)."""
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
        coll = client[db_name][collection_name]
        query = {"id": doc_id} if doc_id else {}
        cursor = coll.find(query, {"_id": 0})
        if limit > 0:
            cursor = cursor.limit(limit)
        return list(cursor)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Read fingerprint documents from MongoDB.")
    parser.add_argument("--uri", default=None, help="MongoDB URI (default: MONGODB_URI or localhost)")
    parser.add_argument("--db", default="fingerprint_db", help="Database name (default: fingerprint_db)")
    parser.add_argument("--collection", default="fingerprints", help="Collection name (default: fingerprints)")
    parser.add_argument("--id", dest="doc_id", default=None, help="Read 1 document by id")
    parser.add_argument("--limit", type=int, default=5, help="Max documents to print, 0 = all (default: 5)")
    args = parser.parse_args()

    docs = read_docs(
        uri=get_uri(args.uri),
        db_name=args.db,
        collection_name=args.collection,
        doc_id=args.doc_id,
        limit=max(0, args.limit),
    )
    print(json.dumps(docs, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
