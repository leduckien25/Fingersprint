"""Command-line interface for single-image fingerprint feature extraction -> JSON file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ExtractionConfig
from .pipeline import extract_features


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fp-extract",
        description=(
            "Extract global and local fingerprint features from 1 input image "
            "and write a structured JSON file."
        ),
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the input fingerprint image file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (default: <image_stem>.json in the current root directory).",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print the extracted JSON directly to stdout instead of writing a file.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of pretty-printed JSON.",
    )
    parser.add_argument(
        "--ridge-count-mode",
        choices=("knn", "all"),
        default="knn",
        help="Pair selection for ridge counting: 'knn' (default) or 'all'.",
    )
    parser.add_argument(
        "--ridge-count-k",
        type=int,
        default=5,
        help="Number of nearest neighbors per minutia when --ridge-count-mode=knn (default: 5).",
    )
    parser.add_argument(
        "--no-resize",
        action="store_true",
        help="Do not resize inputs whose dimensions differ from 96x103.",
    )
    return parser


def _make_config(args: argparse.Namespace) -> ExtractionConfig:
    return ExtractionConfig(
        resize_to_expected=not args.no_resize,
        ridge_count_mode=args.ridge_count_mode,
        ridge_count_k=max(1, args.ridge_count_k),
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(argv)
    config = _make_config(args)
    indent = None if args.compact else 2

    img_path: Path = args.input_path
    if not img_path.is_file():
        parser.error(f"Input image file not found: {img_path}")

    features = extract_features(img_path, config=config)
    json_str = features.to_json(indent=indent)

    if args.stdout:
        print(json_str)
        return 0

    out_path = args.output or (Path.cwd() / f"{img_path.stem}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json_str, encoding="utf-8")
    print(
        json.dumps(
            {
                "output_file": str(out_path.resolve()),
            },
            ensure_ascii=False,
            indent=indent,
        )
    )
    return 0
