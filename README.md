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
│   ├── cluster_dataset.py         # Phân cụm K-Means (k = 8) → output/clustering/, MongoDB
│   ├── evaluate.py                # Đánh giá hệ thống (Phần 4c)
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
│   ├── clustering.py              # Vector đặc trưng (orientation_vector) + K-Means
│   ├── matching.py                # Tầng 2: căn chỉnh, S_minu, S_rc, S_tri, bỏ phiếu theo hạng (rank_fusion)
│   ├── search.py                  # Bộ máy tìm kiếm 2 tầng: dò cụm + cosine → 30 ứng viên → so cục bộ, bỏ phiếu
│   └── cli.py, __init__.py, __main__.py
├── tests/                         # Kiểm thử tự động (pytest)
└── output/                        # (tự sinh) JSON đặc trưng của từng ảnh; clustering/, evaluation/ – không đưa lên git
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

### Bước 3b – Phân cụm (chỉ mục cho tìm kiếm)

```powershell
python scripts\cluster_dataset.py                       # K-Means k=8 trên vector trường hướng -> output/clustering/
python scripts\cluster_dataset.py --save-to-mongodb     # + ghi cluster_id vào từng document và tâm cụm vào cluster_meta
```

Chạy lại mỗi khi thêm ảnh vào CSDL (khoảng 3 s với 1050 ảnh). Nếu không có mô hình cụm loại `orientation`
(hoặc có ảnh chưa được gán cụm), bộ tìm kiếm tự so với toàn bộ CSDL. `--method mixed` giữ cách phân cụm cũ
(PCA + thống kê), cách này không dùng được để tìm kiếm.

### Bước 4 – Tìm kiếm bằng dòng lệnh

```powershell
python scripts\search.py <đường_dẫn_ảnh>
```

Ví dụ:

```text
Ảnh đầu vào: 213__M_Right_ring_finger.BMP
Tìm theo cụm: dò 3/8 cụm gần nhất [5, 7, 4], so với 484/1050 ảnh
5 ảnh giống nhất (độ tương đồng = trung bình phiếu của trường hướng, minutiae, số vân, tam giác; giảm dần)
  1. 553__M_Right_ring_finger.BMP       0.957  (hạng 6 ở tầng 1)   cụm 7
       giá trị: sim=0.885  S_minu=0.305  S_rc=0.230  S_tri=0.773  kiểu vân=1  core=11.3px  delta=–  trục=7.4°
       phiếu (4): sim:0.83 S_minu:1.00 S_rc:1.00 S_tri:1.00
  2. 433__M_Right_ring_finger.BMP       0.931  (hạng 3 ở tầng 1)   cụm 5
  ...
```

Tùy chọn:

| Tùy chọn | Ý nghĩa |
|---|---|
| `--source json` | Đọc đặc trưng từ `output/*.json` thay vì MongoDB (khi không kết nối được) |
| `--fusion cosine` | Chỉ chạy tầng 1 (xếp theo cosine trường hướng), để so sánh |
| `--trace ket_qua.json` | Ghi thêm kết quả trung gian (khoảng cách tới 8 tâm cụm, cụm được dò, 30 ứng viên tầng 1, giá trị và phiếu tầng 2, thời gian) |

### Bước 5 – Giao diện web

```powershell
python -m streamlit run app.py
```

Trình duyệt mở `http://localhost:8501`. Chọn ảnh ở tab **Tải ảnh lên** hoặc **Chọn từ thư mục**;
kết quả hiện ngay: ảnh đầu vào và 5 ảnh giống nhất kèm độ tương đồng, giá trị sim, S_minu, S_rc, S_tri và cụm.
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
    "orientation_reliability": [[0.0, 0.5789, 0.737, "..."], "... 12 hàng"],
    "singular_points": { "core": [52, 60], "delta": [60, 84] },
    "pattern_class": 1,
    "alignment_axis": 71.5651
  },
  "local_features": {
    "minutiae":     [[54, 15, 0], [41, 16, 1], "..."],
    "triangles":    [[5.831, 6.3246, 7.6158, 48.3665, 54.1623, 77.4712, 0, 0, 0], "..."],
    "ridge_counts": [[1, 3, 1], [1, 6, 1], "..."]
  }
}
```

| Trường | Ý nghĩa | Kiểu / miền giá trị |
|---|---|---|
| `id`, `path` | Tên ảnh (khóa) và tên file ảnh gốc | chuỗi |
| `orientation_field` | Góc hướng vân của 144 ô 8×8 (mục 2.1a) | 12×12 số thực, `[0, 180)` độ |
| `orientation_reliability` | Độ tin cậy (coherence) r của từng ô; ô nền / quá mờ có r = 0. Là trọng số trong vector tìm kiếm `[r·cos2θ, r·sin2θ]` (mục 5): thiếu trường này thì góc "rác" của ô nền bị đem so | 12×12 số thực, `[0, 1]` |
| `singular_points.core / delta` | Tọa độ pixel Core / Delta (mục 2.1b) | `[x, y]` hoặc `null` |
| `pattern_class` | Kiểu vân: 0 cung, 1 quai, 2 xoáy (mục 2.1c) | số nguyên hoặc `null` |
| `alignment_axis` | Góc trục căn chỉnh (mục 2.1d) | số thực `[0, 180)` hoặc `null` |
| `minutiae` | `[x, y, t]`, t = 0 kết thúc, 1 rẽ nhánh (mục 2.2a). Mã điểm đếm từ 1 theo thứ tự danh sách | danh sách |
| `triangles` | Vector 9 số `[d1, d2, d3, α1, α2, α3, t1, t2, t3]`, cạnh tăng dần (mục 2.2b) | danh sách |
| `ridge_counts` | `[i, j, n]`: giữa minutiae i và j có n vân (mục 2.2c); mỗi điểm đo với 5 điểm gần nhất | danh sách, `n` có thể `null` |

Tọa độ: `x` = cột, `y` = hàng, gốc ở góc trên trái, trục y hướng xuống (góc tăng theo chiều kim đồng hồ trên ảnh).

---

## 5. Thuật toán tìm kiếm (`clustering.py`, `search.py`, `matching.py`)

Mục tiêu: đưa vào 1 ảnh, trả về **5 ảnh tương đồng nhất**. Tìm theo **2 tầng**: tầng 1 lọc nhanh bằng đặc trưng tổng thể
(vector trường hướng, cosine, truy vấn theo cụm – Lecture 7), tầng 2 so chi tiết các ứng viên bằng đặc trưng cục bộ.

```text
Ảnh mới ─► (1) trích đặc trưng (chỉ giữ trong RAM)
        ─► (2) vector trường hướng v_q (288 số, ‖v_q‖ = 1)
        ─► (3) khoảng cách tới 8 tâm cụm ─► dò 3 cụm gần nhất (≈ 40% CSDL)
        ─► (4) TẦNG 1: sim = cosine(v_q, v_d) với mọi ảnh d trong 3 cụm ─► giữ 30 ảnh sim cao nhất
        ─► (5) TẦNG 2: đọc đặc trưng cục bộ của 30 ảnh (MongoDB: {"id": {"$in": [...]}})
               căn chỉnh ─► S_minu (minutiae), S_rc (số vân), S_tri (tam giác)
        ─► (6) bỏ phiếu: sim, S_minu, S_rc, S_tri mỗi đặc trưng 1 phiếu ─► điểm = trung bình phiếu ─► 5 ảnh đầu
```

Kiểu vân, tâm vân (core), điểm tam giác (delta), góc trục căn chỉnh **chỉ hiển thị**, không bỏ phiếu: chúng được tính từ
trường hướng (thông tin đã có trong `v`), hay thiếu (426/1050 ảnh không có core) và không ổn định khi ảnh xoay nhẹ
(kiểu vân đổi ở khoảng 21% ảnh biến đổi). Khi thử cho chúng bỏ phiếu ở tầng 1, ảnh gốc của ảnh truy vấn bị biến đổi chỉ
còn nằm trong 30 ứng viên ở 49% trường hợp, so với 86% khi lọc bằng cosine.

### Tầng 1 – vector trường hướng và cosine (`clustering.py: orientation_vector`)

Từ trường hướng 12×12 (mục 2.1a), ô k có góc hướng vân θₖ và độ tin cậy rₖ (ô nền: rₖ = 0):

```text
v = [r₁·cos 2θ₁, …, r₁₄₄·cos 2θ₁₄₄, r₁·sin 2θ₁, …, r₁₄₄·sin 2θ₁₄₄],    v ← v / ‖v‖
sim(q, d) = Σᵢ qᵢ·dᵢ = Σₖ r_qk·r_dk·cos(2(θ_qk − θ_dk)) / (‖q‖·‖d‖)
```

- `2θ` vì hướng vân lặp lại sau 180° (1° và 179° gần như cùng hướng).
- Nhân `rₖ` để ô nền, ô mờ không ảnh hưởng; `rₖ` là giá trị do bước trích rút tính ra, không phải trọng số chọn tay.
- `‖q − d‖² = 2 − 2·sim`: ảnh **giống nhất** cũng là ảnh **gần nhất** theo khoảng cách Euclid, nên dùng được K-Means.

### Tầng 2 – so đặc trưng cục bộ (`search.py: _tier2`, `matching.py`)

1. **Căn chỉnh** (`orientation_search`, `refine_alignment`): thử các góc xoay ±30° (bước 5°) và dịch ±12 px (bước 4 px),
   chọn phép biến đổi làm hai trường hướng khớp nhất, rồi tinh chỉnh bằng bỏ phiếu Hough trên các cặp minutiae.
2. **Minutiae** (`pair_minutiae`): sau căn chỉnh, minutia của ảnh truy vấn ghép với minutia cùng loại gần nhất trong
   bán kính 6 px (mỗi điểm ghép tối đa 1 lần). `S_minu = n² / (n_q · n_d)`, n = số cặp ghép được.
3. **Số vân** (`ridge_count_score`): với mỗi cặp minutiae (i, j) đã ghép ở cả hai ảnh, số vân giữa chúng lệch ≤ 1 thì
   tính là khớp. `S_rc` = số cặp khớp / số cặp có số vân của ảnh truy vấn.
4. **Tam giác** (`triangle_shape_score`): hai tam giác giống nhau khi cùng loại 3 đỉnh và 3 cạnh (đã sắp xếp) lệch
   ≤ 2 px – chỉ so hình dạng nên không phụ thuộc xoay, dịch.
   `S_tri = (số tam giác của q có bản giống trong d + số tam giác của d có bản giống trong q) / (n_q + n_d)`.

### Bỏ phiếu theo hạng, không trọng số (`matching.py: rank_fusion`)

Trong 30 ứng viên, mỗi đặc trưng f xếp hạng các ảnh theo giá trị của nó (giá trị cao = hạng 1) và cho mỗi ảnh 1 phiếu:

```text
phiếu_f(d) = (n_f − hạng_f(d)) / (n_f − 1)        ∈ [0, 1]   (hạng 1 được 1, hạng cuối được 0)
điểm(d)    = trung bình các phiếu_f(d) mà d có
```

- Không có trọng số phải dò từ dữ liệu; chỉ thứ tự giá trị có ý nghĩa nên các thang đo khác nhau (cosine, tỉ lệ) không
  cần chuẩn hóa.
- **Có thì xét, không có thì thôi:** đặc trưng không xác định được (ví dụ ảnh không có tam giác) không cho phiếu cho ảnh
  đó và không bị tính là 0; điểm là trung bình các phiếu còn lại.
- Hai ảnh bằng điểm thì ảnh có `sim` cao hơn đứng trước.

### Phân cụm và truy vấn theo cụm (Lecture 7)

- **Phân cụm (offline, `scripts/cluster_dataset.py`):** K-Means++ (khởi tạo 8 tâm, gán mỗi vector vào tâm gần nhất theo
  khoảng cách Euclid, cập nhật tâm = trung bình, lặp đến khi tâm không đổi) trên vector `v` của 1050 ảnh, k = 8.
  Ghi `cluster_id` vào từng document và 8 tâm cụm vào `cluster_meta`.
- **Truy vấn (`search.py: probe_clusters`):** `d_k = ‖v_q − c_k‖` tới 8 tâm, dò **3 cụm gần nhất** ("multi-probe:
  search 2–3 nearest clusters to avoid missing border points"), tầng 1 chỉ tính `sim` với các ảnh trong 3 cụm đó.
- **Mục đích là tìm nhanh hơn, không phải đúng hơn**: tốt nhất là bằng cách so toàn bộ. Silhouette ≈ 0,14 (vân tay không
  chia thành nhóm tách biệt rõ) nên cụm đóng vai trò chỉ mục. Nếu không có mô hình cụm loại `orientation` (hoặc có ảnh
  chưa được gán cụm), hệ thống tự so với toàn bộ CSDL.

Chọn k = 8, dò 3 cụm (thử nghiệm trên 1050 ảnh, mỗi ảnh lần lượt làm truy vấn; "giữ" = tỉ lệ ảnh trong top 5 của cách
so toàn bộ):

| k | dò 1 cụm | dò 2 cụm | dò 3 cụm |
|---|---|---|---|
| 4 | giữ 82% top 5 / so 25% CSDL | 97% / 50% | 99,5% / 76% |
| 8 (chọn) | 75% / 13% | 93% / 26% | **99% / 39%** |
| 16 | 64% / 7% | 87% / 14% | 96% / 22% |
| Cách cũ (PCA + kiểu vân + thống kê, k = 4) | 76% / 29% | 88% / 47% | 94% / 67% |

### Đánh giá (Phần 4c)

```powershell
python scripts/cluster_dataset.py      # cần có output/clustering/ để đo cách tìm theo cụm
python scripts/evaluate.py             # đọc output/*.json; ảnh biến đổi lấy từ ../../Fingerprint_Req1_RoNet
```

So 3 cách trên cùng dữ liệu, in ra và ghi `output/evaluation/evaluation.json`: **2 tầng, theo cụm** (mặc định),
**2 tầng, so toàn bộ** ở tầng 1, và **chỉ tầng 1** (cosine). Kết quả ngày 03/12/2026 (1050 ảnh):

| Tiêu chí | 2 tầng, theo cụm | 2 tầng, toàn bộ | Chỉ tầng 1 |
|---|---|---|---|
| Ảnh có sẵn tự đứng hạng 1 | 100% | 100% | 100% |
| 4 ảnh còn lại cùng kiểu vân (ngẫu nhiên 43,9%; kiểu vân không dùng khi xếp hạng) | 83,2% | 83,0% | 84,9% |
| Ảnh CSDL bị xoay ≤ 5°, dịch ±4 px, thêm nhiễu (40 ảnh): ảnh gốc hạng 1 / trong top 5 | 57% / 95% | 57% / 95% | 68% / 80% |
| Ảnh CSDL bị xoay 6–15° (40 ảnh): ảnh gốc hạng 1 / trong top 5 | 40% / 55% | 40% / 55% | 28% / 40% |
| Tầng 1 phải so | 39,6% CSDL | 100% | 39,6% |
| Top 5 trùng với "2 tầng, toàn bộ" | 99,1% | – | – |
| Ảnh của top 5 thay đổi so với chỉ tầng 1 | 56,2% | – | – |
| Thời gian tìm (sau khi trích đặc trưng ≈ 115 ms) | 144 ms | 143 ms | 1 ms |

- Tầng 2 đưa ảnh gốc của ảnh bị biến đổi vào top 5 nhiều hơn (80% → 95%, 40% → 55%),
  nhưng tỉ lệ ảnh gốc đứng hạng 1 khi xoay ≤ 5° giảm (68% → 57%): trong 40 ảnh này, có ảnh khác được nhiều phiếu
  minutiae / số vân / tam giác hơn ảnh gốc.
- Tầng 2 mất khoảng 5 ms cho mỗi ứng viên (30 ứng viên: 140–170 ms); tầng 1 dưới 2 ms.
- Tìm theo cụm chỉ ảnh hưởng tầng 1: so 39,6% CSDL, 99,1% ảnh của top 5 giống khi so toàn bộ.

## 6. Kiểm thử

```powershell
python -m pytest -q tests
```

`tests/test_matching.py`, `tests/test_rank_fusion.py`, `tests/test_cluster_search.py` dùng dữ liệu tự tạo (không cần ảnh hay MongoDB): so khớp cục bộ, bỏ phiếu theo hạng, tìm 2 tầng, vector và dò cụm.
Các test trong `test_cli_and_dataset.py` cần thư mục `Fingerprint_Req1_1050/` nằm trong dự án; nếu không có sẽ được bỏ qua.
