"""Cluster the 1,050 fingerprint records and output cluster_id assignments + model.

Default method "orientation" builds the index used by the cluster-based search (search.py):
    python scripts/cluster_dataset.py                      # -> output/clustering/*.json
    python scripts/cluster_dataset.py --save-to-mongodb    # + cluster_id per document, cluster_meta
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from pymongo import ASCENDING, MongoClient, UpdateOne
from pymongo.errors import PyMongoError

from fingerprint_extractor.clustering import ClusterModel, _parse_pattern_code, fit_clusters
from fingerprint_extractor.pipeline import extract_features

ROOT_DIR = Path(__file__).resolve().parent.parent
# Default number of clusters for method="orientation" (search index). Measured on the 1,050 prints with
# multi-probe search over the 3 nearest clusters: k=8 keeps 99.2% of the full-search top-5 while
# comparing the query with only ~39% of the database (k=4: 99.5% / 76%, k=16: 95.8% / 22%).
DEFAULT_ORIENTATION_K = 8
_IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _resolve_uri(cli_uri: str | None) -> str:
    if cli_uri:
        return cli_uri
    if os.environ.get("MONGODB_URI"):
        return os.environ["MONGODB_URI"]
    env_file = ROOT_DIR / ".env"
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "MONGODB_URI":
                uri = val.strip().strip('"').strip("'")
                if uri:
                    return uri
    return "mongodb://localhost:27017"


def _open_mongo_client(
    uri: str,
    *,
    timeout_ms: int = 10000,
    tls_ca_file: str | None = None,
    tls_allow_invalid_certificates: bool = False,
    client_factory: Any = None,
) -> Any:
    factory = client_factory or MongoClient
    kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": timeout_ms}
    if tls_allow_invalid_certificates:
        kwargs["tlsAllowInvalidCertificates"] = True

    resolved_ca = tls_ca_file
    if resolved_ca is None and factory is MongoClient:
        try:
            import certifi  # type: ignore[import-not-found]

            resolved_ca = certifi.where()
        except ImportError:
            resolved_ca = None
    if resolved_ca:
        kwargs["tlsCAFile"] = resolved_ca

    return factory(uri, **kwargs)


def _format_mongo_error_hint(exc: Exception) -> str:
    msg = str(exc)
    hints: list[str] = []
    if "TLSV1_ALERT_INTERNAL_ERROR" in msg or "SSL handshake failed" in msg:
        hints.append(
            "TLS handshake bi tu choi boi MongoDB Atlas hoac mang trung gian. "
            "Kiem tra theo thu tu:\n"
            "  1) MongoDB Atlas -> Security -> Network Access -> IP Access List: "
            "them IP hien tai (hoac 0.0.0.0/0 khi test), vi IP thay doi khien Atlas tra ve TLSV1_ALERT_INTERNAL_ERROR.\n"
            "  2) Kiem tra Cluster tren MongoDB Atlas xem co dang bi Pause khong.\n"
            "  3) Tat VPN/Proxy hoac kiem tra firewall co chan cong 27017.\n"
            "  4) Thu chay nhanh voi du lieu da phan cum san: "
            ".venv\\Scripts\\python.exe scripts\\cluster_dataset.py --source existing --save-to-mongodb"
        )
    return "\n".join(hints)


def _load_from_json_dir(input_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"JSON directory not found: {input_dir}")
    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json files found in {input_dir}")
    records: list[tuple[str, dict[str, Any]]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_id = payload.get("id") or path.stem
        records.append((str(doc_id), payload))
    return records


def _load_from_image_dir(input_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {input_dir}")
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"No image files found in {input_dir}")
    return [(path.stem, extract_features(path).to_dict()) for path in files]


def _load_from_mongodb_client(
    client: Any,
    db_name: str,
    collection_name: str,
) -> list[tuple[str, dict[str, Any]]]:
    coll = client[db_name][collection_name]
    records: list[tuple[str, dict[str, Any]]] = []
    for doc in coll.find({}, {"_id": 0}):
        doc_id = doc.get("id")
        if doc_id:
            records.append((str(doc_id), doc))
    if not records:
        raise RuntimeError(f"No records found in MongoDB {db_name}.{collection_name}")
    return records


def _load_from_mongodb(
    uri: str,
    db_name: str,
    collection_name: str,
    *,
    timeout_ms: int = 10000,
    tls_ca_file: str | None = None,
    tls_allow_invalid_certificates: bool = False,
    client_factory: Any = None,
) -> list[tuple[str, dict[str, Any]]]:
    with _open_mongo_client(
        uri,
        timeout_ms=timeout_ms,
        tls_ca_file=tls_ca_file,
        tls_allow_invalid_certificates=tls_allow_invalid_certificates,
        client_factory=client_factory,
    ) as client:
        client.admin.command("ping")
        return _load_from_mongodb_client(client, db_name, collection_name)


def _write_clusters_to_mongo_client(
    client: Any,
    assignments: list[dict[str, Any]],
    model_dict: dict[str, Any],
    *,
    db_name: str,
    collection_name: str,
    batch_size: int = 200,
) -> dict[str, Any]:
    db = client[db_name]
    coll = db[collection_name]
    coll.create_index([("cluster_id", ASCENDING)], name="idx_cluster_id")

    modified = 0
    matched = 0
    step = max(1, batch_size)
    for idx in range(0, len(assignments), step):
        chunk = assignments[idx : idx + step]
        ops = [
            UpdateOne({"id": item["id"]}, {"$set": {"cluster_id": item["cluster_id"]}})
            for item in chunk
        ]
        res = coll.bulk_write(ops, ordered=False)
        matched += int(res.matched_count)
        modified += int(res.modified_count)

    db["cluster_meta"].replace_one(
        {"_id": "kmeans_model"},
        {"_id": "kmeans_model", **model_dict},
        upsert=True,
    )
    return {"matched_count": matched, "modified_count": modified, "meta_collection": "cluster_meta"}


def _save_clusters_to_mongodb(
    assignments: list[dict[str, Any]],
    model_dict: dict[str, Any],
    *,
    uri: str,
    db_name: str,
    collection_name: str,
    batch_size: int = 200,
    timeout_ms: int = 10000,
    tls_ca_file: str | None = None,
    tls_allow_invalid_certificates: bool = False,
    client_factory: Any = None,
) -> dict[str, Any]:
    with _open_mongo_client(
        uri,
        timeout_ms=timeout_ms,
        tls_ca_file=tls_ca_file,
        tls_allow_invalid_certificates=tls_allow_invalid_certificates,
        client_factory=client_factory,
    ) as client:
        client.admin.command("ping")
        return _write_clusters_to_mongo_client(
            client,
            assignments,
            model_dict,
            db_name=db_name,
            collection_name=collection_name,
            batch_size=batch_size,
        )


def cluster_dataset(
    *,
    source: str = "json",
    input_dir: Path | None = None,
    out_dir: Path = ROOT_DIR / "output" / "clustering",
    k: int | None = None,
    k_min: int = 4,
    k_max: int = 12,
    pca_dims: int = 16,
    method: str = "orientation",
    save_to_mongodb: bool = False,
    uri: str | None = None,
    db_name: str = "fingerprint_db",
    collection_name: str = "fingerprints",
    batch_size: int = 200,
    timeout_ms: int = 10000,
    tls_ca_file: str | None = None,
    tls_allow_invalid_certificates: bool = False,
    client_factory: Any = None,
) -> dict[str, Any]:
    """Run clustering across the full dataset and export cluster_id assignments + model."""
    t0 = time.perf_counter()
    resolved_uri = _resolve_uri(uri)
    needs_mongo = source == "mongodb" or save_to_mongodb

    mongo_ctx = (
        _open_mongo_client(
            resolved_uri,
            timeout_ms=timeout_ms,
            tls_ca_file=tls_ca_file,
            tls_allow_invalid_certificates=tls_allow_invalid_certificates,
            client_factory=client_factory,
        )
        if needs_mongo
        else nullcontext(None)
    )

    with mongo_ctx as mongo_client:
        if mongo_client is not None:
            mongo_client.admin.command("ping")

        model_path = out_dir / "cluster_model.json"
        assignments_path = out_dir / "cluster_assignments.json"
        cluster_sizes: Counter[int] = Counter()
        pattern_per_cluster: dict[int, Counter[str]] = defaultdict(Counter)

        if source == "existing":
            if not model_path.is_file() or not assignments_path.is_file():
                raise FileNotFoundError(
                    f"Existing clustering files not found in {out_dir}. Run with --source json first."
                )
            model = ClusterModel.load(model_path)
            assignments = json.loads(assignments_path.read_text(encoding="utf-8"))
            k_sweep: list[dict[str, Any]] = []
            for item in assignments:
                cid = int(item["cluster_id"])
                pat = item.get("pattern_class")
                pat_key = "null" if pat is None else str(pat)
                cluster_sizes[cid] += 1
                pattern_per_cluster[cid][pat_key] += 1
        else:
            if source == "json":
                target_dir = input_dir or (ROOT_DIR / "output")
                records = _load_from_json_dir(target_dir)
            elif source == "images":
                target_dir = input_dir or (ROOT_DIR / "Fingerprint_Req1_1050")
                records = _load_from_image_dir(target_dir)
            elif source == "mongodb":
                records = _load_from_mongodb_client(mongo_client, db_name, collection_name)
            else:
                raise ValueError(f"Unsupported source: {source!r}")

            ids = [doc_id for doc_id, _ in records]
            payloads = [doc for _, doc in records]

            k_fit = k if (k is not None or method != "orientation") else DEFAULT_ORIENTATION_K
            model, cluster_ids, k_sweep = fit_clusters(
                payloads,
                k=k_fit,
                k_min=k_min,
                k_max=k_max,
                pca_dims=pca_dims,
                method=method,
            )

            assignments = []
            for doc_id, doc, cid in zip(ids, payloads, cluster_ids):
                pat = _parse_pattern_code(doc.get("global_features", {}))
                pat_key = "null" if pat is None else str(pat)
                cluster_sizes[cid] += 1
                pattern_per_cluster[cid][pat_key] += 1
                assignments.append(
                    {
                        "id": doc_id,
                        "cluster_id": cid,
                        "pattern_class": pat,
                    }
                )

            out_dir.mkdir(parents=True, exist_ok=True)
            model.save(model_path)
            assignments_path.write_text(
                json.dumps(assignments, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        mongo_result: dict[str, Any] | None = None
        if save_to_mongodb:
            mongo_result = _write_clusters_to_mongo_client(
                mongo_client,
                assignments,
                model.to_dict(),
                db_name=db_name,
                collection_name=collection_name,
                batch_size=batch_size,
            )

    return {
        "source": source,
        "method": model.method,
        "total_records": len(assignments),
        "selected_k": model.k,
        "silhouette_score": model.silhouette_score,
        "inertia": model.inertia,
        "k_sweep": k_sweep,
        "cluster_sizes": {str(cid): cluster_sizes[cid] for cid in sorted(cluster_sizes)},
        "pattern_per_cluster": {
            str(cid): dict(sorted(pattern_per_cluster[cid].items()))
            for cid in sorted(pattern_per_cluster)
        },
        "model_path": str(model_path.resolve()),
        "assignments_path": str(assignments_path.resolve()),
        "mongodb_update": mongo_result,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run K-Means++ clustering across the 1,050 fingerprint records to assign cluster_id."
    )
    parser.add_argument(
        "--source",
        choices=("json", "images", "mongodb", "existing"),
        default="json",
        help="Input source: 'json' (output/*.json), 'images', 'mongodb', or 'existing' (precomputed output/clustering).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional custom input directory for --source json or --source images.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "output" / "clustering",
        help="Output directory for cluster_model.json and cluster_assignments.json.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Fixed number of clusters (if omitted, automatically picks best k in [--k-min, --k-max]).",
    )
    parser.add_argument("--k-min", type=int, default=4, help="Min K for auto selection (default: 4).")
    parser.add_argument("--k-max", type=int, default=12, help="Max K for auto selection (default: 12).")
    parser.add_argument("--pca-dims", type=int, default=16, help="PCA dimensions for orientation field (default: 16).")
    parser.add_argument(
        "--method",
        choices=("orientation", "mixed"),
        default="orientation",
        help="orientation (default): cluster the orientation-field vector the search uses (index for "
        f"cluster-based search, k={DEFAULT_ORIENTATION_K} unless --k is given); mixed: original PCA + statistics vector.",
    )
    parser.add_argument(
        "--save-to-mongodb",
        action="store_true",
        help="Write cluster_id back to MongoDB documents and store cluster_meta.",
    )
    parser.add_argument("--uri", type=str, default=None, help="MongoDB URI (default: MONGODB_URI/.env/localhost).")
    parser.add_argument("--db", type=str, default="fingerprint_db", help="MongoDB database name.")
    parser.add_argument("--collection", type=str, default="fingerprints", help="MongoDB collection name.")
    parser.add_argument("--batch-size", type=int, default=200, help="MongoDB bulk_write batch size.")
    parser.add_argument("--timeout-ms", type=int, default=10000, help="MongoDB server selection timeout in ms.")
    parser.add_argument("--tls-ca-file", type=str, default=None, help="Optional CA certificate file for TLS.")
    parser.add_argument(
        "--tls-allow-invalid-certificates",
        action="store_true",
        help="Debug option to bypass TLS certificate verification.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = cluster_dataset(
            source=args.source,
            input_dir=args.input_dir,
            out_dir=args.out_dir,
            k=args.k,
            k_min=args.k_min,
            k_max=args.k_max,
            pca_dims=args.pca_dims,
            method=args.method,
            save_to_mongodb=args.save_to_mongodb,
            uri=args.uri,
            db_name=args.db,
            collection_name=args.collection,
            batch_size=args.batch_size,
            timeout_ms=args.timeout_ms,
            tls_ca_file=args.tls_ca_file,
            tls_allow_invalid_certificates=args.tls_allow_invalid_certificates,
        )
    except (FileNotFoundError, ValueError, RuntimeError, PyMongoError) as exc:
        print(f"Clustering failed: {exc}", file=sys.stderr)
        hint = _format_mongo_error_hint(exc)
        if hint:
            print(f"\n[Goi y khac phuc]\n{hint}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
