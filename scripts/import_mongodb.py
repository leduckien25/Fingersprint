"""Import extracted fingerprint JSON documents into a MongoDB collection."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    from pymongo import ASCENDING, MongoClient, ReplaceOne
    from pymongo.errors import PyMongoError
except ImportError as exc:  # pragma: no cover - guarded for environments missing pymongo
    MongoClient = None  # type: ignore[assignment]
    ReplaceOne = None  # type: ignore[assignment]
    ASCENDING = 1  # type: ignore[assignment]
    PyMongoError = Exception  # type: ignore[assignment,misc]
    _IMPORT_ERROR: Exception | None = exc
else:
    _IMPORT_ERROR = None

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_INPUT_DIR = _ROOT_DIR / "output"
_DEFAULT_URI = "mongodb://localhost:27017"
_DEFAULT_URL_BASE = "https://cdn.jsdelivr.net/gh/leduckien25/SOCOFing_Filtered_3000@main"
_REQUIRED_KEYS = ("global_features", "local_features")


def _load_env_file(env_path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE pairs from a local .env file if present."""
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def _resolve_uri(cli_uri: str | None, root_dir: Path = _ROOT_DIR) -> str:
    """Resolve MongoDB connection URI from CLI arg, env var, .env, or local default."""
    if cli_uri:
        return cli_uri
    env_uri = os.environ.get("MONGODB_URI")
    if env_uri:
        return env_uri
    dotenv_uri = _load_env_file(root_dir / ".env").get("MONGODB_URI")
    return dotenv_uri or _DEFAULT_URI


def _mask_uri(uri: str) -> str:
    """Hide credentials in MongoDB connection URIs before printing to stdout."""
    return re.sub(r"://([^/:@]+):([^/@]+)@", r"://\1:***@", uri)


def _load_documents(input_dir: Path, url_base: str = _DEFAULT_URL_BASE) -> list[dict[str, Any]]:
    """Load and validate all exported fingerprint JSON files from input_dir."""
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"JSON input directory not found: {input_dir}. "
            "Ensure exported *.json files exist there or pass --input-dir <dir>."
        )

    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json files found in {input_dir}")

    base = url_base.rstrip("/")
    docs: list[dict[str, Any]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {path.name}, got {type(payload).__name__}")
        missing = [key for key in _REQUIRED_KEYS if key not in payload]
        if missing:
            raise ValueError(f"Missing required keys {missing} in {path.name}")
        doc_id = payload.get("id") or path.stem
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"Derived 'id' must be a non-empty string in {path.name}")
        doc_url = payload.get("url") or f"{base}/{doc_id}.BMP"
        docs.append({"id": doc_id, "url": doc_url, **payload})

    return docs


def _ensure_indexes(collection: Any) -> list[str]:
    """Create lookup and similarity-filtering indexes on the target collection."""
    specs: list[tuple[list[tuple[str, int]], dict[str, Any]]] = [
        ([("id", ASCENDING)], {"name": "idx_id_unique", "unique": True}),
        ([("global_features.pattern_class", ASCENDING)], {"name": "idx_pattern_class"}),
    ]
    created: list[str] = []
    for keys, opts in specs:
        created.append(collection.create_index(keys, **opts))
    return created


def import_documents(
    input_dir: Path,
    uri: str,
    db_name: str,
    collection_name: str,
    *,
    url_base: str = _DEFAULT_URL_BASE,
    batch_size: int = 200,
    timeout_ms: int = 5000,
    drop: bool = False,
    create_indexes: bool = True,
    dry_run: bool = False,
    client_factory: Any = None,
) -> dict[str, Any]:
    """Load JSON documents and bulk-upsert them into MongoDB by unique 'id'."""
    t0 = time.perf_counter()
    docs = _load_documents(input_dir, url_base=url_base)
    step = max(1, batch_size)

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "input_dir": str(input_dir.resolve()),
        "uri": _mask_uri(uri),
        "database": db_name,
        "collection": collection_name,
        "total_documents": len(docs),
        "matched_count": 0,
        "modified_count": 0,
        "upserted_count": 0,
        "indexes": [],
    }

    if dry_run:
        summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
        return summary

    factory = client_factory or MongoClient
    if factory is None:
        raise RuntimeError(
            "pymongo is required to connect to MongoDB. Run `uv sync` to install dependencies."
        ) from _IMPORT_ERROR

    client = factory(uri, serverSelectionTimeoutMS=timeout_ms)
    try:
        client.admin.command("ping")
        collection = client[db_name][collection_name]

        if drop:
            collection.delete_many({})

        if create_indexes:
            summary["indexes"] = _ensure_indexes(collection)

        for idx in range(0, len(docs), step):
            chunk = docs[idx : idx + step]
            ops = [ReplaceOne({"id": doc["id"]}, doc, upsert=True) for doc in chunk]
            result = collection.bulk_write(ops, ordered=False)
            summary["matched_count"] += int(result.matched_count)
            summary["modified_count"] += int(result.modified_count)
            summary["upserted_count"] += int(result.upserted_count)

        summary["collection_count"] = int(collection.count_documents({}))
    finally:
        client.close()

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import extracted fingerprint JSON files into MongoDB."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=_DEFAULT_INPUT_DIR,
        help="Directory containing exported *.json feature files (default: ./output).",
    )
    parser.add_argument(
        "--uri",
        type=str,
        default=None,
        help="MongoDB connection URI (falls back to MONGODB_URI env/.env or mongodb://localhost:27017).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="fingerprint_db",
        help="Target MongoDB database name (default: fingerprint_db).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="fingerprints",
        help="Target MongoDB collection name (default: fingerprints).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Number of documents per bulk_write batch (default: 200).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=5000,
        help="MongoDB server selection timeout in milliseconds (default: 5000).",
    )
    parser.add_argument(
        "--drop",
        action="store_true",
        help="Delete all existing documents in the target collection before importing.",
    )
    parser.add_argument(
        "--no-indexes",
        action="store_true",
        help="Skip creating query/unique indexes on the target collection.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate JSON files without connecting or writing to MongoDB.",
    )
    parser.add_argument(
        "--url-base",
        type=str,
        default=_DEFAULT_URL_BASE,
        help="Base URL prefix stored as 'url' in MongoDB (<url-base>/<id>.BMP).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(argv)
    uri = _resolve_uri(args.uri)

    try:
        summary = import_documents(
            input_dir=args.input_dir,
            uri=uri,
            db_name=args.db,
            collection_name=args.collection,
            url_base=args.url_base,
            batch_size=args.batch_size,
            timeout_ms=args.timeout_ms,
            drop=args.drop,
            create_indexes=not args.no_indexes,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError, RuntimeError, PyMongoError) as exc:
        print(f"MongoDB import failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
