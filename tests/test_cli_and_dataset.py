"""Integration tests for CLI single-image JSON output and real dataset images."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fingerprint_extractor.pipeline import extract_features

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "Fingerprint_Req1_1050"
SAMPLE_IMAGE = DATASET_DIR / "114__F_Left_index_finger.BMP"


def _assert_matches_target_schema(payload: dict) -> None:
    assert set(payload.keys()) == {"global_features", "local_features"}

    gf = payload["global_features"]
    assert set(gf.keys()) == {
        "orientation_field",
        "orientation_valid",
        "orientation_reliability",
        "singular_points",
        "pattern_class",
        "alignment_axis",
    }

    ori = gf["orientation_field"]
    assert isinstance(ori, list) and len(ori) == 12
    for a_row in ori:
        assert isinstance(a_row, list) and len(a_row) == 12
        assert all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v < 180.0 for v in a_row)

    valid = gf["orientation_valid"]
    assert isinstance(valid, list) and len(valid) == 12
    for v_row in valid:
        assert isinstance(v_row, list) and len(v_row) == 12
        assert all(type(v) is bool for v in v_row)
    assert any(any(v_row) for v_row in valid)

    rel = gf["orientation_reliability"]
    assert isinstance(rel, list) and len(rel) == 12
    for r_row, v_row in zip(rel, valid):
        assert isinstance(r_row, list) and len(r_row) == 12
        assert all(isinstance(r, (int, float)) and not isinstance(r, bool) and 0.0 <= r <= 1.0 for r in r_row)
        assert all(r == 0.0 for r, v in zip(r_row, v_row) if not v)

    sp = gf["singular_points"]
    assert set(sp.keys()) == {"core", "delta"}
    for pt in (sp["core"], sp["delta"]):
        if pt is not None:
            assert isinstance(pt, list) and len(pt) == 2
            assert all(type(coord) is int for coord in pt)

    pat = gf["pattern_class"]
    assert pat is None or (type(pat) is int and pat in (0, 1, 2))

    align = gf["alignment_axis"]
    assert align is None or (
        isinstance(align, (int, float)) and not isinstance(align, bool) and 0.0 <= align < 180.0
    )

    lf = payload["local_features"]
    assert set(lf.keys()) == {"minutiae", "triangles", "triangle_ids", "ridge_counts"}

    minutiae = lf["minutiae"]
    assert isinstance(minutiae, list)
    for pt in minutiae:
        assert isinstance(pt, list) and len(pt) == 3
        x, y, t = pt
        assert type(x) is int and 0 <= x <= 95
        assert type(y) is int and 0 <= y <= 102
        assert type(t) is int and t in (0, 1)

    triangles = lf["triangles"]
    assert isinstance(triangles, list)
    for vec in triangles:
        assert isinstance(vec, list) and len(vec) == 9
        d1, d2, d3 = vec[0:3]
        a1, a2, a3 = vec[3:6]
        t1, t2, t3 = vec[6:9]
        assert all(isinstance(s, (int, float)) and not isinstance(s, bool) and s > 0 for s in (d1, d2, d3))
        assert d1 <= d2 <= d3
        assert all(isinstance(a, (int, float)) and not isinstance(a, bool) and 0 < a < 180 for a in (a1, a2, a3))
        assert abs((a1 + a2 + a3) - 180.0) < 0.05
        assert all(type(t) is int and t in (0, 1) for t in (t1, t2, t3))

    # triangle_ids: 3 mã minutiae (1-based), song song với triangles; đỉnh m đối diện cạnh d(m+1)
    tri_ids = lf["triangle_ids"]
    assert isinstance(tri_ids, list) and len(tri_ids) == len(triangles)
    for ids, vec in zip(tri_ids, triangles):
        assert isinstance(ids, list) and len(ids) == 3 and len(set(ids)) == 3
        assert all(type(i) is int and 1 <= i <= len(minutiae) for i in ids)
        pts = [minutiae[i - 1] for i in ids]
        for m in range(3):
            assert pts[m][2] == vec[6 + m]  # loại điểm khớp với vector_9
            a, b = pts[(m + 1) % 3], pts[(m + 2) % 3]
            assert abs(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 - vec[m]) < 1e-3

    rc = lf["ridge_counts"]
    assert isinstance(rc, list)
    for entry in rc:
        assert isinstance(entry, list) and len(entry) == 3
        i_id, j_id, n_val = entry
        assert type(i_id) is int and i_id >= 1
        assert type(j_id) is int and j_id >= 1
        assert n_val is None or (type(n_val) is int and n_val >= 0)


@pytest.mark.skipif(not DATASET_DIR.is_dir(), reason="Fingerprint_Req1_1050 dataset not present")
def test_doc_named_examples_and_json_invariants():
    expected_classes = {
        "114__F_Left_index_finger.BMP": 1,     # Loop with Core & Delta
        "336__M_Right_little_finger.BMP": 1,   # Loop
        "435__F_Right_middle_finger.BMP": 1,   # Loop
        "184__M_Left_index_finger.BMP": 2,     # Whorl
        "18__M_Right_middle_finger.BMP": 1,    # Low-core Loop
        "427__M_Right_thumb_finger.BMP": 0,    # Arch / core below frame
        "217__M_Right_thumb_finger.BMP": 0,    # Thick diagonal arch
    }

    for fname, expected_code in expected_classes.items():
        path = DATASET_DIR / fname
        feat = extract_features(path)
        assert feat.is_extractable is True

        payload = json.loads(feat.to_json())
        _assert_matches_target_schema(payload)
        assert payload["global_features"]["pattern_class"] == expected_code
        assert payload["global_features"]["alignment_axis"] is not None
        assert len(payload["local_features"]["minutiae"]) > 5
        assert len(payload["local_features"]["triangles"]) > 0
        assert len(payload["local_features"]["ridge_counts"]) > 0


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="Sample BMP image not present")
def test_cli_single_image_default_root_stdout_and_custom_file(tmp_path: Path):
    # 1. Default run writes <image_stem>.json directly in the current root directory
    default_proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "extract.py"), str(SAMPLE_IMAGE)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    default_out = tmp_path / f"{SAMPLE_IMAGE.stem}.json"
    assert default_out.is_file()
    summary = json.loads(default_proc.stdout)
    assert set(summary.keys()) == {"output_file"}
    assert Path(summary["output_file"]) == default_out.resolve()

    default_data = json.loads(default_out.read_text(encoding="utf-8"))
    _assert_matches_target_schema(default_data)

    # 2. --stdout --compact prints full JSON directly to stdout
    stdout_proc = subprocess.run(
        [sys.executable, "-m", "fingerprint_extractor", str(SAMPLE_IMAGE), "--stdout", "--compact"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    stdout_data = json.loads(stdout_proc.stdout)
    assert stdout_data == default_data

    # 3. -o writes to a custom output file
    out_file = tmp_path / "custom" / "features.json"
    subprocess.run(
        [sys.executable, str(ROOT_DIR / "extract.py"), str(SAMPLE_IMAGE), "-o", str(out_file)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8")) == default_data

    # 4. Batch mode and directory inputs are rejected
    batch_proc = subprocess.run(
        [sys.executable, "-m", "fingerprint_extractor", str(DATASET_DIR), "--batch"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert batch_proc.returncode != 0

    dir_proc = subprocess.run(
        [sys.executable, "-m", "fingerprint_extractor", str(DATASET_DIR)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert dir_proc.returncode != 0


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="Sample BMP image not present")
def test_extract_py_default_image_path():
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    import extract

    argv = extract._default_argv()
    assert len(argv) == 3
    assert Path(argv[0]).is_file()
    assert argv[1] == "-o"
    assert Path(argv[2]) == ROOT_DIR / f"{Path(argv[0]).stem}.json"
