# Fingerprint Feature Extractor (`fingerprint-extractor`)

Python project implementing the fingerprint feature extraction pipeline described in `CSDLDPT03 (1).docx` and calibrated on the 1,050-image `Fingerprint_Req1_1050` dataset (`96 × 103` BMP images).

Given **1 input fingerprint image**, the pipeline extracts both **global** and **local** structural descriptors and outputs **1 strict JSON object**.

## Implemented Algorithms

### Preprocessing & Enhancement
- Grayscale normalization (`103 × 96` canonical coordinates, keeping original coordinate alignment).
- Automatic detection & edge-replicated masking of synthetic scanner frame borders (e.g. `2px` gray top/left and `4px` black right/bottom borders present across `Fingerprint_Req1_1050`).
- Foreground ROI segmentation (`roi_mask` + eroded `roi_interior_mask`).
- Local contrast normalization (CLAHE + local mean/std normalization), ridge period estimation, and orientation-guided 16-angle Gabor enhancement + binarization.

### Global Features
1. **Orientation Field (`global_features.orientation_field`)**:
   - `8 × 8` non-overlapping block grid (`12 × 12` blocks on `103 × 96`), Sobel gradients ($S_x, S_y$), doubled-angle vector accumulation ($V_x, V_y$), block reliability/coherence, validity mask, and tangent angles in $[0^\circ, 180^\circ)$.
2. **Singular Points (`global_features.singular_points`)**:
   - Poincaré Index over `3 × 3` clockwise neighborhoods to locate `Core` ($P = +1/2$ or $+1$) and `Delta` ($P = -1/2$) in pixel coordinates $(8j+4, 8i+4)$, plus $R=2$ loop check and `"determined"` / `"undetermined"` status.
3. **Pattern Classification (`global_features.pattern_class`)**:
   - `0` = Arch (`Vân cung`), `1` = Loop (`Vân quai`), `2` = Whorl (`Vân xoáy`), or `null` (`Chưa xác định`).
4. **Alignment Axis (`global_features.alignment_axis`)**:
   - Reference angle in $[0^\circ, 180^\circ)$ covering all 4 singularity cases:
     - Case 1: Core $\to$ Delta
     - Case 2: Core $\to$ midpoint $M$ of upper arch endpoints $A, B$
     - Case 3: Delta $\to$ circumcenter $O$ of upper arch $A, B, C$
     - Case 4: Angle bisector of $\angle AOB$ from circumcenter $O$

### Local Features
5. **Minutiae (`local_features.minutiae`)**:
   - Vectorized Zhang-Suen thinning to 1-pixel skeleton + Crossing Number (`CN = 1` $\to$ `0` Ridge Ending, `CN = 3` $\to$ `1` Bifurcation) within `roi_interior_mask`.
6. **k-NN Minutiae Triangles (`local_features.triangles`)**:
   - For each minutia, $k=2$ nearest non-collinear neighbors, Law of Cosines angles, sorted sides $d_1 \le d_2 \le d_3$ with corresponding opposite angles and vertex types packed as `vector_9`.
7. **Inter-Minutia Ridge Counts (`local_features.ridge_counts`)**:
   - Line interpolation ($N = \max(|\Delta x|, |\Delta y|)$) and $0 \to 1$ skeleton transition counting across neighboring minutiae pairs `(from_id, to_id, ridge_count)`.

## Setup

Using `uv`:
```powershell
uv sync --extra dev
```

Or using `.venv` directly after syncing:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Usage

### Single Image $\to$ Direct JSON File
```powershell
# 1. Paste image path into IMAGE_PATH in extract.py, then run directly:
.venv\Scripts\python.exe extract.py

# 2. Or pass the image path via CLI (writes <image_stem>.json in project root):
uv run fp-extract Fingerprint_Req1_1050\114__F_Left_index_finger.BMP
.venv\Scripts\python.exe extract.py Fingerprint_Req1_1050\114__F_Left_index_finger.BMP

# Optional: custom output path or print JSON to stdout
.venv\Scripts\python.exe -m fingerprint_extractor Fingerprint_Req1_1050\114__F_Left_index_finger.BMP -o custom_output.json
.venv\Scripts\python.exe extract.py Fingerprint_Req1_1050\114__F_Left_index_finger.BMP --stdout
```

CLI options:
- `-o, --output <path>`: optional custom path for the output JSON file (default: `<image_stem>.json` in the current root directory).
- `--stdout`: print the JSON output directly to stdout instead of writing a file.
- `--compact`: emit single-line JSON.
- `--ridge-count-mode {knn,all}`: neighbor selection mode for ridge counting (default `knn`).
- `--ridge-count-k <int>`: number of nearest neighbors per minutia in `knn` mode (default `5`).
- `--no-resize`: keep input dimensions if image is not `96 × 103`.

### Python Library API
```python
from fingerprint_extractor import extract_features

features = extract_features("Fingerprint_Req1_1050/114__F_Left_index_finger.BMP")
json_str = features.to_json()
data_dict = features.to_dict()
```

### Import Exported JSONs to MongoDB
```powershell
# Validate JSONs in output/ without writing (--dry-run)
.venv\Scripts\python.exe scripts\import_mongodb.py --dry-run

# Import into local MongoDB (default: mongodb://localhost:27017, db: fingerprint_db, collection: fingerprints)
.venv\Scripts\python.exe scripts\import_mongodb.py

# Or pass MongoDB Atlas / custom URI (or set MONGODB_URI in env / .env)
.venv\Scripts\python.exe scripts\import_mongodb.py --uri "mongodb+srv://<user>:<password>@<cluster>/" --db fingerprint_db --collection fingerprints --drop
```

### Read Documents from MongoDB
```powershell
# Read first 5 documents
.venv\Scripts\python.exe scripts\read_mongodb.py

# Read 1 record by id, or read all (--limit 0)
.venv\Scripts\python.exe scripts\read_mongodb.py --id 114__F_Left_index_finger
.venv\Scripts\python.exe scripts\read_mongodb.py --limit 0
```

## Project Layout
```text
csdldpt/
├── pyproject.toml
├── README.md
├── extract.py
├── scripts/
│   ├── import_mongodb.py
│   └── read_mongodb.py
├── src/fingerprint_extractor/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── orientation.py
│   ├── singular_points.py
│   ├── pattern_classifier.py
│   ├── alignment.py
│   ├── minutiae.py
│   ├── triangles.py
│   ├── ridge_count.py
│   ├── pipeline.py
│   └── cli.py
└── tests/
    ├── test_algorithms.py
    ├── test_cli_and_dataset.py
    ├── test_import_mongodb.py
    └── test_read_mongodb.py
```
