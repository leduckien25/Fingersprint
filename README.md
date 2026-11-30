# Hệ CSDL lưu trữ và tìm kiếm ảnh vân tay (`fingerprint-extractor`)

Bài tập lớn môn Hệ CSDL đa phương tiện – Nhóm 03.

Hệ thống gồm 2 phần:

1. **Trích rút và lưu trữ đặc trưng (Phần 3):** trích các đặc trưng tổng thể và cục bộ của 1050 ảnh vân tay
   (BMP 96 × 103) theo Chương 2 của báo cáo, lưu mỗi ảnh thành 1 document trong **MongoDB**.
2. **Tìm kiếm (Phần 4) và giao diện (Phần 5):** đưa vào **1 ảnh mới**, hệ thống trả về **5 ảnh giống nhất**,
   xếp **giảm dần** theo độ tương đồng.

---

## 1. Cấu trúc thư mục

```text
Fingersprint/
├── app.py                         # Giao diện web (Streamlit): chọn 1 ảnh → 5 ảnh giống nhất
├── extract.py                     # Trích đặc trưng 1 ảnh → <tên_ảnh>.json
├── pyproject.toml, uv.lock
├── .env                           # MONGODB_URI=... (không đưa lên git)
├── scripts/
│   ├── extract_all.py             # Trích đặc trưng cả thư mục ảnh → output/*.json
│   ├── import_mongodb.py          # Nạp output/*.json lên MongoDB
│   ├── read_mongodb.py            # Đọc / xem document trong MongoDB
│   └── search.py                  # Tìm kiếm bằng dòng lệnh: 1 ảnh → 5 ảnh giống nhất
├── src/fingerprint_extractor/
│   ├── config.py                  # Tham số trích rút
│   ├── preprocessing.py           # Tiền xử lý: khung viền, ROI, chuẩn hóa, Gabor, nhị phân
│   ├── orientation.py             # Trường hướng 12×12 (mục 2.1a)
│   ├── singular_points.py         # Core / Delta – chỉ số Poincaré (mục 2.1b)
│   ├── pattern_classifier.py      # Kiểu vân (mục 2.1c)
│   ├── alignment.py               # Góc trục căn chỉnh (mục 2.1d)
│   ├── minutiae.py                # Làm mảnh Zhang-Suen + Crossing Number (mục 2.2a)
│   ├── triangles.py               # Tam giác k-NN (mục 2.2b)
│   ├── ridge_count.py             # Số vân giữa 2 minutiae (mục 2.2c)
│   ├── models.py                  # Cấu trúc dữ liệu + xuất JSON
│   ├── pipeline.py                # Ghép các bước trích rút
│   ├── matching.py                # Công thức so sánh 2 vân tay (Vòng 1, Vòng 2, trộn điểm)
│   ├── search.py                  # Bộ máy tìm kiếm, đọc đặc trưng từ MongoDB
│   └── cli.py, __init__.py, __main__.py
├── tests/                         # Kiểm thử tự động (pytest)
└── output/                        # (tự sinh) JSON đặc trưng của từng ảnh – không đưa lên git
```

---

## 2. Cài đặt

Cần Python ≥ 3.11.

```powershell
# Cách 1: dùng uv (theo pyproject.toml)
uv sync --extra dev
python -m pip install streamlit          # chỉ cần cho giao diện app.py

# Cách 2: dùng pip
python -m pip install numpy opencv-python-headless pillow scipy pymongo streamlit pytest
```

Kết nối MongoDB: tạo file `.env` ở thư mục gốc dự án:

```text
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>/
```

Nếu không có `.env` và không truyền `--uri`, các script dùng `mongodb://localhost:27017`.
Với MongoDB Atlas, IP của máy chạy code phải có trong mục **Network Access** của Atlas
(nếu chưa có sẽ gặp lỗi `SSL handshake failed`).

---

## 3. Cách chạy

### Bước 1 – Trích đặc trưng toàn bộ ảnh (chạy 1 lần)

```powershell
python scripts\extract_all.py <thư_mục_ảnh> -o output
# ví dụ:
python scripts\extract_all.py ..\..\Fingerprint_Req1_RoNet -o output
```

Mỗi ảnh tạo 1 file `output/<tên_ảnh>.json` (có thêm `id` và `path`). Một ảnh lỗi không làm dừng cả lô;
cuối cùng script in số ảnh thành công / lỗi. Khoảng 110 ms/ảnh (≈ 2 phút cho 1050 ảnh).

Trích 1 ảnh riêng lẻ: `python extract.py <đường_dẫn_ảnh>` (ghi `<tên_ảnh>.json`).

### Bước 2 – Nạp vào MongoDB

```powershell
python scripts\import_mongodb.py --dry-run     # chỉ kiểm tra file JSON, không ghi
python scripts\import_mongodb.py --drop        # xóa dữ liệu cũ trong collection rồi nạp lại
```

Database `fingerprint_db`, collection `fingerprints`. Ghi đè theo `id` (`ReplaceOne` + `upsert`),
tạo chỉ mục duy nhất trên `id`.

### Bước 3 – Xem dữ liệu trong MongoDB

```powershell
python scripts\read_mongodb.py                                   # 5 document đầu
python scripts\read_mongodb.py --id 114__F_Left_index_finger     # 1 ảnh
```

Hoặc xem bằng MongoDB Compass / Atlas Data Explorer.

### Bước 4 – Tìm kiếm bằng dòng lệnh

```powershell
python scripts\search.py <đường_dẫn_ảnh>
```

Ví dụ:

```text
Ảnh đầu vào: 213__M_Right_ring_finger.BMP
5 ảnh giống nhất (độ tương đồng giảm dần):
  1. 553__M_Right_ring_finger.BMP       0.921
  2. 433__M_Right_ring_finger.BMP       0.917
  3. 559__M_Right_middle_finger.BMP     0.914
  4. 377__M_Right_ring_finger.BMP       0.914
  5. 400__M_Right_middle_finger.BMP     0.913
```

Tùy chọn:

| Tùy chọn | Ý nghĩa |
|---|---|
| `--source json` | Đọc đặc trưng từ `output/*.json` thay vì MongoDB (khi không kết nối được) |
| `--trace ket_qua.json` | Ghi thêm kết quả trung gian (điểm từng thành phần, 10 ứng viên đầu Vòng 1, các cặp minutiae ghép được) |

### Bước 5 – Giao diện web

```powershell
python -m streamlit run app.py
```

Trình duyệt mở `http://localhost:8501`. Chọn ảnh ở tab **Tải ảnh lên** hoặc **Chọn từ thư mục**;
kết quả hiện ngay: ảnh đầu vào và 5 ảnh giống nhất kèm độ tương đồng.
Giao diện **chỉ đọc đặc trưng từ MongoDB**. Ảnh kết quả được hiển thị từ thư mục ảnh của CSDL
(mặc định `Fingerprint_Req1_1050/` trong dự án hoặc `../../Fingerprint_Req1_RoNet/`, đổi được ở thanh bên).
Lần chạy đầu Streamlit hỏi email: để trống và nhấn Enter.

---

## 4. Cấu trúc dữ liệu (1 ảnh = 1 document)

```json
{
  "id": "114__F_Left_index_finger",
  "path": "114__F_Left_index_finger.BMP",
  "global_features": {
    "orientation_field":       [[103.64, 110.03, 120.76, "..."], "... 12 hàng"],
    "orientation_valid":       [[false, false, false, "..."], "... 12 hàng"],
    "orientation_reliability": [[0.0, 0.5789, 0.737, "..."], "... 12 hàng"],
    "singular_points": { "core": [52, 60], "delta": [60, 84] },
    "pattern_class": 1,
    "alignment_axis": 71.5651
  },
  "local_features": {
    "minutiae":     [[54, 15, 0], [41, 16, 1], "..."],
    "triangles":    [[5.831, 6.3246, 7.6158, 48.3665, 54.1623, 77.4712, 0, 0, 0], "..."],
    "triangle_ids": [[6, 3, 1], "..."],
    "ridge_counts": [[1, 3, 1], [1, 6, 1], "..."]
  }
}
```

| Trường | Ý nghĩa | Kiểu / miền giá trị |
|---|---|---|
| `id`, `path` | Tên ảnh (khóa) và tên file ảnh gốc | chuỗi |
| `orientation_field` | Góc hướng vân của 144 ô 8×8 (mục 2.1a) | 12×12 số thực, `[0, 180)` độ |
| `orientation_valid` | Ô có vân (`true`) hay ô nền / quá mờ (`false`) | 12×12 boolean |
| `orientation_reliability` | Độ tin cậy (coherence) của từng ô, bằng 0 ở ô không hợp lệ | 12×12 số thực, `[0, 1]` |
| `singular_points.core / delta` | Tọa độ pixel Core / Delta (mục 2.1b) | `[x, y]` hoặc `null` |
| `pattern_class` | Kiểu vân: 0 cung, 1 quai, 2 xoáy (mục 2.1c) | số nguyên hoặc `null` |
| `alignment_axis` | Góc trục căn chỉnh (mục 2.1d) | số thực `[0, 180)` hoặc `null` |
| `minutiae` | `[x, y, t]`, t = 0 kết thúc, 1 rẽ nhánh (mục 2.2a). Mã điểm đếm từ 1 theo thứ tự danh sách | danh sách |
| `triangles` | Vector 9 số `[d1, d2, d3, α1, α2, α3, t1, t2, t3]`, cạnh tăng dần (mục 2.2b) | danh sách |
| `triangle_ids` | Mã 3 đỉnh của từng tam giác, song song với `triangles`; đỉnh thứ m đối diện cạnh d(m+1) | danh sách `[i, j, k]` |
| `ridge_counts` | `[i, j, n]`: giữa minutiae i và j có n vân (mục 2.2c); mỗi điểm đo với 5 điểm gần nhất | danh sách, `n` có thể `null` |

Tọa độ: `x` = cột, `y` = hàng, gốc ở góc trên trái, trục y hướng xuống (góc tăng theo chiều kim đồng hồ trên ảnh).

---

## 5. Thuật toán tìm kiếm (`matching.py`, `search.py`)

Mục tiêu: trả về **5 ảnh tương đồng nhất** với ảnh đầu vào. Lúc tìm, hệ thống chỉ so **đặc trưng đã trích**:
đặc trưng của ảnh đầu vào (tính ngay, không lưu) với đặc trưng đã lưu của từng ảnh trong CSDL, theo một công
thức cố định. Thêm ảnh mới vào CSDL chỉ cần trích đặc trưng và nạp vào MongoDB, **không phải đổi trọng số hay code**.

```text
Ảnh mới ─► trích đặc trưng (chỉ giữ trong RAM)
        ─► Vòng 1 (bộ tổng thể, mọi ảnh trong CSDL): S_global = S_orient ─► 30 ứng viên
        ─► Vòng 2 (bộ cục bộ, 30 ứng viên): S_local = 0,5·S_minu + 0,3·S_rc + 0,2·S_tri
        ─► S = 0,8·S_global + 0,2·S_local ─► 5 ảnh, sắp giảm dần
```

### Trọng số được suy ra từ định nghĩa đặc trưng

1. **Chỉ trường hướng được tính điểm trong bộ tổng thể.** Tâm vân (2.1b), kiểu vân (2.1c), trục căn chỉnh (2.1d)
   đều được tính **từ chính ma trận trường hướng 12×12** (chỉ số Poincaré). Cộng thêm chúng là đếm cùng một
   thông tin hai lần, kèm sai số làm tròn của chúng. Chúng vẫn được tính và hiển thị để giải thích kết quả.
2. **Bộ cục bộ chỉ chiếm phần nhỏ (0,2).** Mục 2.3: bộ tổng thể phân nhóm theo hình dạng, hướng vân; bộ cục bộ
   bổ sung chi tiết để phân biệt các ảnh có cấu trúc chung gần giống nhau → chỉ được đổi thứ tự các ảnh gần
   bằng điểm tổng thể, không được lấn át hình dạng.
3. Trong bộ cục bộ: minutiae là đặc trưng gốc (0,5); số vân (0,3) và tam giác (0,2) được xây trên chính các
   minutiae đó nên dùng để xác nhận cặp điểm đã ghép.

### Công thức

**S_orient (mục 2.1a).** Với mỗi phép biến đổi nhỏ (xoay −5°/0/+5°, dịch −4/0/+4 px = nửa khối 8 px), mỗi ô của
ảnh truy vấn được đưa sang ô tương ứng của ảnh trong CSDL:

```text
s = Σ w_q·w_d·cos(2(θ_q + φ − θ_d)) / Σ w_q·w_d        (w = ô hợp lệ × độ tin cậy, chỉ ô hợp lệ ở cả hai ảnh)
S_orient = clip((s − 0,5) / 0,5, 0, 1)                  (s = 0,5 ↔ lệch góc trung bình ≈ 30°)
```

Chỉ cho xoay/dịch nhỏ vì ảnh cùng khung, vùng vân nằm giữa (mục 1.3); cho xoay ±30°, dịch ±12 px thì gần như
ảnh nào cũng "khớp" và mất khác biệt nhìn thấy được.

**S_local (mục 2.2)**, tính trên 30 ứng viên, sau khi căn chỉnh minutiae (điểm xuất phát: phép xoay/dịch ±30°,
±12 px cho trường hướng khớp nhất, rồi bỏ phiếu ±8°):
`S_minu = n² / (n_q · n_d)` (n cặp minutiae cùng loại cách ≤ 6 px), `S_rc` = tỉ lệ cặp lân cận có số vân khớp
(lệch ≤ 1), `S_tri` = tỉ lệ tam giác có 3 đỉnh đều ghép được thành một tam giác của ảnh kia.

### Kiểm chứng bằng số liệu trên máy (không dùng để đặt trọng số)

Dùng 2 tiêu chí khách quan, không cần người chấm:

- **Cùng tay và cùng loại ngón** (lấy từ tên file): lần lượt lấy từng ảnh trong 1050 ảnh làm truy vấn, đo tỉ lệ
  ảnh trong top 5 (trừ chính nó) cùng tay, cùng loại ngón. Chọn ngẫu nhiên đạt 0,119.
- **Chụp lại cùng ngón**: 60 ảnh được xoay ±12°, dịch ±6 px, thêm nhiễu rồi trích lại đặc trưng; ảnh gốc phải
  đứng đầu.

| Cấu hình | Cùng tay + ngón (P@5) | Chụp lại: hạng 1 / top 5 |
|---|---|---|
| Chỉ trường hướng (λ = 0) | 0,484 | 0,47 / 0,82 |
| **Hiện tại: trường hướng + 0,2·cục bộ** | **0,483** (khác biệt trong sai số) | **0,72 / 0,93** |
| Thêm kiểu vân + tâm vân (0,1 + 0,1) | 0,469 (kém hơn có ý nghĩa, KTC 95% [−0,025; −0,005]) | 0,65 / 0,90 |
| λ = 0,3 | 0,475 (kém hơn có ý nghĩa) | 0,78 / 0,97 |
| So trường hướng với xoay ±30°, dịch ±12 px | 0,477 | – |

Hai tiêu chí cho cùng kết luận với lập luận ở trên. Các tham số nằm trong `SearchConfig` (`search.py`).

Dùng trong Python:

```python
from fingerprint_extractor.search import FingerprintSearchEngine, MongoFeatureStore

engine = FingerprintSearchEngine(MongoFeatureStore("mongodb+srv://..."))
for c in engine.search("anh_moi.bmp").results:
    print(c.rank, c.path, round(c.score, 3))
```

---

## 6. Kiểm thử

```powershell
python -m pytest -q tests
```

`tests/test_matching.py` kiểm tra phần so khớp bằng dữ liệu tự tạo (không cần ảnh hay MongoDB).
Các test trong `test_cli_and_dataset.py` cần thư mục `Fingerprint_Req1_1050/` nằm trong dự án; nếu không có sẽ được bỏ qua.
