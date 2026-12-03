# Các thay đổi so với code trên git

So sánh với commit mới nhất trên git: **`9dd1436`** – *feat: add script to import fingerprint JSON documents into MongoDB with unit tests*.
Các thay đổi dưới đây **chưa được commit**.

## Tóm tắt

| Loại | File | Nội dung |
|---|---|---|
| Sửa | `src/fingerprint_extractor/models.py` | JSON xuất ra có thêm 3 trường: `orientation_valid`, `orientation_reliability`, `triangle_ids` |
| Sửa | `tests/test_cli_and_dataset.py` | Kiểm tra thêm 3 trường mới |
| Sửa | `README.md` | Viết lại toàn bộ (tiếng Việt), thêm phần tìm kiếm và giao diện |
| Mới | `scripts/extract_all.py` | Trích đặc trưng cả thư mục ảnh → `output/*.json` |
| Mới | `src/fingerprint_extractor/matching.py` | Các công thức so sánh 2 vân tay |
| Mới | `src/fingerprint_extractor/search.py` | Bộ máy tìm kiếm: 1 ảnh → 5 ảnh giống nhất |
| Mới | `scripts/search.py` | Lệnh tìm kiếm bằng dòng lệnh |
| Mới | `app.py` | Giao diện web (Streamlit) |
| Mới | `tests/test_matching.py` | Kiểm thử phần so khớp |
| Mới | `CHANGES.md` | File này |

Các file khác (`preprocessing.py`, `orientation.py`, `singular_points.py`, `pattern_classifier.py`, `alignment.py`,
`minutiae.py`, `triangles.py`, `ridge_count.py`, `pipeline.py`, `cli.py`, `config.py`, `extract.py`,
`scripts/import_mongodb.py`, `scripts/read_mongodb.py`, `pyproject.toml`, `.gitignore`) **không thay đổi**.
Thuật toán trích rút đặc trưng giữ nguyên; chỉ thay đổi những gì được ghi ra JSON.

---

## 1. File đã sửa

### 1.1. `src/fingerprint_extractor/models.py` (+9 dòng)

Hàm `FingerprintFeatures.to_dict()` ghi thêm 3 trường. Cả 3 giá trị **đã được code cũ tính sẵn** nhưng trước đây
không được ghi ra JSON.

| Trường mới | Nằm trong | Lấy từ | Vì sao cần |
|---|---|---|---|
| `orientation_valid` | `global_features` | `OrientationFieldResult.valid_mask` | Ô nền vẫn có một giá trị góc "rác". Thiếu trường này thì khi so trường hướng, ô nền của 2 ảnh bị coi là "giống nhau" và làm sai kết quả |
| `orientation_reliability` | `global_features` | `OrientationFieldResult.reliability` | Dùng làm trọng số: ô vân rõ được tính nhiều hơn ô mờ |
| `triangle_ids` | `local_features` | `MinutiaTriangle.point_ids` | Vector 9 số chỉ có hình dạng tam giác, không có vị trí. Cần mã 3 đỉnh để biết tam giác nằm ở đâu, từ đó căn chỉnh 2 ảnh và ghép minutiae |

Quy ước của `triangle_ids`: mã minutiae đếm từ 1, cùng thứ tự với vector 9 số; `triangle_ids[k][m]` là đỉnh
**đối diện** cạnh `d(m+1)` của tam giác thứ k.

Vector 9 số trong `triangles` **giữ nguyên** như báo cáo (mục 2.2b).

### 1.2. `tests/test_cli_and_dataset.py` (+29 / −1 dòng)

Hàm `_assert_matches_target_schema` kiểm tra thêm:

- `orientation_valid`: 12×12 giá trị boolean, có ít nhất 1 ô hợp lệ.
- `orientation_reliability`: 12×12 số trong `[0, 1]`, bằng 0 ở mọi ô không hợp lệ.
- `triangle_ids`: cùng số phần tử với `triangles`; 3 mã khác nhau, nằm trong phạm vi danh sách minutiae;
  loại điểm khớp với 3 số cuối của vector; **độ dài 3 cạnh tính lại từ tọa độ 3 đỉnh khớp với `d1, d2, d3`**.

### 1.3. `README.md`

Viết lại toàn bộ bằng tiếng Việt: cấu trúc thư mục mới, cài đặt, 5 bước chạy (trích rút → nạp MongoDB → xem dữ liệu
→ tìm kiếm → giao diện), bảng mô tả các trường dữ liệu, mô tả thuật toán tìm kiếm, cách chạy test.

---

## 2. File mới

### 2.1. `scripts/extract_all.py`

Trước đây chỉ trích được từng ảnh (`extract.py`, `cli.py`), trong khi `import_mongodb.py` lại đọc cả thư mục `output/`.
Script này nối hai bước đó:

```powershell
python scripts\extract_all.py <thư_mục_ảnh> -o output
```

- Mỗi ảnh ghi ra `output/<tên_ảnh>.json`, thêm `id` (tên ảnh, dùng làm khóa khi nạp MongoDB) và `path` (tên file ảnh,
  dùng để hiển thị kết quả).
- Một ảnh lỗi không làm dừng cả lô; cuối cùng in số ảnh thành công / lỗi và thời gian.
- Chạy được cả khi chưa cài package (tự thêm `src/` vào đường dẫn import).

### 2.2. `src/fingerprint_extractor/matching.py`

Các phép tính độ giống nhau giữa ảnh truy vấn và ảnh trong CSDL:

| Hàm | Làm gì |
|---|---|
| `OrientationDB.from_global_docs` | Gom trường hướng của N ảnh thành ma trận `(N × 144)` để tính một lần |
| `orientation_search` | **Vòng 1**: so trường hướng dưới 637 phép xoay/dịch, chỉ tính các ô hợp lệ ở cả 2 ảnh, có trọng số độ tin cậy; viết thành 3 phép nhân ma trận |
| `refine_alignment` | Tinh chỉnh phép căn chỉnh bằng bỏ phiếu trên các cặp minutiae |
| `pair_minutiae` | Ghép minutiae cùng loại, cách nhau ≤ 6 px, mỗi điểm ghép 1 lần |
| `triangle_score` | `S_tri` – dùng `triangle_ids` |
| `ridge_count_score` | `S_rc` – so số vân giữa các cặp điểm đã ghép |
| `match_local` | **Vòng 2**: gọi 4 hàm trên, trả về `S_minu = n²/(n_q·n_d)`, `S_tri`, `S_rc`, các cặp điểm |
| `fuse` | Trộn điểm: trung bình có trọng số, bỏ qua thành phần `None` |

### 2.3. `src/fingerprint_extractor/search.py`

- `MongoFeatureStore`: đọc đặc trưng từ MongoDB. Lúc khởi động đọc `global_features` của mọi ảnh (1 lần);
  mỗi lần tìm đọc `local_features` của 50 ứng viên theo `id` (`{"id": {"$in": [...]}}`).
- `JsonFeatureStore`: đọc cùng dữ liệu từ `output/*.json` (dùng khi không có mạng).
- `SearchConfig`: tham số tìm kiếm (50 ứng viên, lưới xoay ±30°/5°, dịch ±12/4 px, bán kính ghép 6 px,
  trọng số `(0.9, 0.1, 0, 0)`).
- `FingerprintSearchEngine.search(ảnh)`: trích đặc trưng ảnh truy vấn (chỉ giữ trong bộ nhớ, **không ghi vào CSDL**)
  → Vòng 1 → Vòng 2 → trộn điểm → 5 ảnh xếp giảm dần.

### 2.4. `scripts/search.py`

```powershell
python scripts\search.py <đường_dẫn_ảnh>          # in 5 ảnh giống nhất + độ tương đồng
```

Tùy chọn: `--source json` (đọc `output/` thay vì MongoDB), `--trace file.json` (ghi kết quả trung gian).

### 2.5. `app.py`

Giao diện web Streamlit: chọn ảnh (tải lên hoặc chọn từ thư mục) → hiện ảnh đầu vào và 5 ảnh giống nhất kèm độ tương đồng.
Chỉ đọc đặc trưng từ MongoDB; dữ liệu được nạp 1 lần và dùng lại giữa các lần tìm (`st.cache_resource`).

```powershell
python -m streamlit run app.py
```

### 2.6. `tests/test_matching.py`

6 test dùng dữ liệu tự tạo (không cần ảnh hay MongoDB): phép xoay tọa độ; Vòng 1 tìm đúng ảnh và đúng góc xoay;
ô nền không được tính; ghép minutiae khôi phục đúng phép biến đổi đã biết; `S_tri`, `S_rc`; `fuse` bỏ qua `None`.

---

## 3. Ảnh hưởng và việc cần làm

1. **Định dạng JSON thay đổi**: dữ liệu cũ trong MongoDB thiếu 3 trường mới. Cần trích lại và nạp lại:
   ```powershell
   python scripts\extract_all.py <thư_mục_ảnh> -o output
   python scripts\import_mongodb.py --drop
   ```
   Việc này **đã làm ngày 30/11/2026** trên collection `fingerprint_db.fingerprints` (Atlas): 1050/1050 ảnh, 0 lỗi.
   Nếu vẫn còn document cũ, phần tìm kiếm vẫn chạy (coi mọi ô là hợp lệ, độ tin cậy = 1, không tính `S_tri`)
   nhưng kết quả kém chính xác hơn.
2. **Thư viện mới**: `app.py` cần `streamlit`, chưa có trong `pyproject.toml` → cài bằng `python -m pip install streamlit`.
   Các phần khác chỉ dùng thư viện đã có (`numpy`, `opencv-python-headless`, `pillow`, `scipy`, `pymongo`).
3. **Kiểm thử**: `python -m pytest -q tests` → 17 đạt, 3 bỏ qua (3 test cần thư mục `Fingerprint_Req1_1050/` trong dự án).
4. **Không đưa lên git**: thư mục `output/` (đã có trong `.gitignore`) và file `.env`.

---

## 4. Cập nhật 30/11/2026 – đổi cách kết hợp đặc trưng khi xếp hạng

Yêu cầu: 5 ảnh tương đồng nhất với ảnh đầu vào (không cần cùng ngón / cùng người). Vấn đề của cách cũ:

1. Vòng 1 cho xoay ±30°, dịch ±12 px rồi lấy phép tốt nhất → gần như mọi ảnh đều đạt `S_orient` ≈ 0,9x, khác biệt
   nhìn thấy được (vị trí tâm, hướng vân) bị "căn chỉnh mất".
2. `S_minu` có trọng số đủ lớn để lấn át khoảng chênh `S_orient` giữa các ứng viên → thứ hạng bị xáo trộn.
3. Kiểu vân, vị trí tâm (mục 2.1b, c), số vân và tam giác (2.2b, c) không được tính vào điểm.

Cách mới: `S = 0,8·S_global + 0,2·S_local`, `S_global = S_orient` (so gần như nguyên vị trí: ±5°, ±4 px;
tâm vân và kiểu vân suy ra từ trường hướng nên trọng số 0, chỉ hiển thị),
`S_local = 0,5·S_minu + 0,3·S_rc + 0,2·S_tri` trên 30 ứng viên có `S_global` cao nhất.
Lý do chọn trọng số và số liệu kiểm chứng trên 1050 ảnh: README mục 5.

| File | Nội dung |
|---|---|
| `matching.py` | `OrientationDB` lưu thêm tọa độ tâm vân; thêm `orientation_similarity`, `class_similarity`, `core_similarity`, `fuse_arrays`, `local_score`, `combine_scores` |
| `search.py` | `SearchConfig`, `Candidate`, `FingerprintSearchEngine` theo công thức mới; bỏ chế độ "2 tầng" |
| `app.py` | Bỏ lựa chọn "Cách xếp hạng"; thêm ô "Hiện điểm thành phần" |
| `scripts/search.py` | Bỏ `--ranking`; thêm `--detail` |
| `tests/test_matching.py` | Thêm 3 test cho các hàm mới (20 đạt, 3 bỏ qua) |
| `README.md` | Viết lại mục 5 |

Không cần trích lại đặc trưng hay nạp lại MongoDB: chỉ dùng các trường đã có
(`orientation_field/valid/reliability`, `singular_points.core`, `pattern_class`, `local_features`).

---

## 5. Cập nhật 03/12/2026 – tìm kiếm bằng cosine + truy vấn theo cụm (Lecture 7)

Thay cách xếp hạng ở mục 4 (trộn điểm `0,8·S_global + 0,2·S_local`) bằng đúng mô hình của Lecture 7 – Vector database
and Clustering, **không còn trọng số phải chọn từ dữ liệu**:

1. Mỗi ảnh → vector đặc trưng `v = [r·cos 2θ, r·sin 2θ]` của 144 ô trường hướng (r = độ tin cậy, ô nền r = 0), `‖v‖ = 1`.
2. K-Means++ (k = 8) trên các vector → `cluster_id` + 8 tâm cụm.
3. Truy vấn: `d_k = ‖v_q − c_k‖` tới 8 tâm → dò 3 cụm gần nhất (multi-probe).
4. `sim(q, d) = Σ qᵢ·dᵢ / (‖q‖·‖d‖)` (cosine) với mọi ảnh trong 3 cụm → sắp giảm dần → 5 ảnh đầu.

| File | Nội dung |
|---|---|
| `src/fingerprint_extractor/search.py` | Viết lại: `FingerprintSearchEngine` giữ ma trận vector (N × 288), `probe_clusters` (dò cụm), `search_features` (cosine + sắp xếp); bỏ vòng so minutiae và trộn điểm; `SearchConfig(top_k, use_clusters, n_probe)`; `Candidate(rank, id, path, score, cluster_id)`; `SearchResult.clusters`; store đọc `cluster_meta` (MongoDB) hoặc `output/clustering/` (JSON); tự so toàn bộ nếu thiếu mô hình cụm loại `orientation` |
| `src/fingerprint_extractor/clustering.py` | Thêm `orientation_vector` và `method="orientation"` cho `fit_clusters` / `vectorize_for_model` / `ClusterModel` (trường `method`; mặc định `"mixed"` = cách cũ của Kiên, giữ nguyên) |
| `scripts/cluster_dataset.py` | Thêm `--method` (mặc định `orientation`, k = 8 nếu không truyền `--k`) |
| `src/fingerprint_extractor/matching.py` | `orientation_search` viết lại dạng véc-tơ (cùng kết quả, nhanh hơn 4–5 lần); `OrientationDB.cluster_id`, `subset()`. Module này **không còn dùng** trong tìm kiếm |
| `app.py`, `scripts/search.py` | Hiện độ tương đồng cosine, cụm của từng ảnh và các cụm đã dò; bỏ `--detail` / điểm thành phần |
| `scripts/evaluate.py` (mới) | Đánh giá theo cụm vs so toàn bộ (README mục 5) |
| `tests/test_cluster_search.py` (mới) | 4 test: vector trường hướng, cosine = tổng r_q·r_d·cos 2Δθ và ‖q−d‖² = 2 − 2·sim, dò đúng cụm, tự so toàn bộ |
| `README.md` | Viết lại mục 5; thêm Bước 3b (phân cụm); cập nhật ví dụ lệnh tìm kiếm |

Kết quả trên 1050 ảnh (theo cụm / so toàn bộ): ảnh có sẵn đứng hạng 1 100% / 100%; 4 ảnh còn lại cùng kiểu vân 84,9% /
84,8% (ngẫu nhiên 43,9%), cùng tay + loại ngón 48,2% / 48,3% (ngẫu nhiên 11,9%); top 5 trùng 99,8%; so 39,6% CSDL.
So với cách trộn điểm cũ: độ giống nội dung tương đương (85,5% / 48,7%), nhưng nhận ra ảnh **cùng ngón bị xoay** kém hơn
(xoay ≤ 5°: hạng 1 68% thay vì 90%) vì không còn căn chỉnh và so minutiae – không thuộc yêu cầu Phần 4.

Test: 31 đạt / 3 bỏ qua.

**Đã ghi lên MongoDB Atlas (03/12/2026):** `python scripts\cluster_dataset.py --source json --method orientation --save-to-mongodb`
→ thay mô hình `mixed` k = 4 của Kiên bằng mô hình `orientation` k = 8: `cluster_meta.kmeans_model` (method `orientation`,
8 tâm cụm 288 chiều) và `cluster_id` của 1050/1050 document (khớp `output/clustering/cluster_assignments.json`).
Kích thước cụm: 100, 113, 123, 136, 158, 147, 94, 179. Phân cụm chạy lại cho kết quả giống hệt bản trước đó (1050/1050,
tâm cụm lệch 0,0), nên số liệu trong báo cáo không đổi. Tìm kiếm từ MongoDB giờ dò 3/8 cụm (370/1050 ảnh với ảnh thử
`114_xoay12_dich4_-5.png`), top 5 như báo cáo.
Bản sao lưu mô hình cũ: `output/clustering_backup/mongo_mixed_cluster_meta.json`, `mongo_mixed_cluster_ids.json`.

---

## 6. Cập nhật 03/12/2026 – bỏ `orientation_valid` và `triangle_ids` khỏi JSON / MongoDB

Trong 3 trường thêm ở mục 1.1, chỉ giữ trường nào có tác dụng khi lưu trữ hoặc truy vấn. Kiểm tra trên 1050 file `output/*.json`:

| Trường | Kết quả kiểm tra | Quyết định |
|---|---|---|
| `orientation_reliability` | Là `r` trong vector tìm kiếm / phân cụm `v = [r·cos2θ, r·sin2θ]` (mục 5). Bỏ đi thì góc "rác" ở ô nền bị đem so | **Giữ** |
| `orientation_valid` | `orientation.py` đã đặt `r = 0` ở mọi ô không hợp lệ (0 ô vi phạm / 151.200 ô) → `valid × r = r`. Vector chỉ dùng `r`: chênh lệch tối đa 0,0; top 5 giống hệt 1050/1050 ảnh. Chiếm 7,0% dung lượng dữ liệu | **Bỏ** (thừa) |
| `triangle_ids` | Chỉ `matching.triangle_score` dùng; `matching.py` không còn được tìm kiếm gọi (mục 5). Không có index, không có truy vấn nào đọc. Chiếm 6,2% dung lượng | **Bỏ** (không dùng) |

| File | Nội dung |
|---|---|
| `models.py` | `to_dict()` không ghi `orientation_valid`, `triangle_ids` |
| `clustering.py`, `search.py` | Trọng số `w = orientation_reliability` (bỏ nhân `orientation_valid`); trace `n_valid_blocks` → `n_blocks_used` (số ô có r > 0) |
| `matching.py` | Bỏ `triangle_score`, `LocalMatch.s_tri`; `local_score = 0,5·S_minu + 0,3·S_rc` (module vẫn không dùng trong tìm kiếm) |
| `tests/*` | Bỏ kiểm tra 2 trường; ô nền trong test = `r = 0` |
| `README.md`, `SCHEMA.md` | Bỏ 2 trường; ghi lý do giữ `orientation_reliability` |

Test: 31 đạt / 3 bỏ qua.

**Dữ liệu (đã làm 03/12/2026):** thuật toán trích rút không đổi, chỉ bớt 2 khóa, nên xóa 2 trường trên dữ liệu có sẵn
(không trích lại; không dùng `import_mongodb.py --drop` vì `ReplaceOne` xóa mất `cluster_id` đã ghi trên Atlas):

- `output/*.json`: 1050 file đã bỏ 2 trường.
- MongoDB Atlas `fingerprint_db.fingerprints`:
  `updateMany({}, {$unset: {"global_features.orientation_valid": "", "local_features.triangle_ids": ""}})` → 1050/1050 document;
  `cluster_id`, `path` và 4 index giữ nguyên; `global_features` + `local_features` khớp `output/*.json` 1050/1050.
- Tìm kiếm thử ảnh `114_xoay12_dich4_-5.png` (MongoDB và JSON): top 5 giống bảng kết quả trong `Phan4_abc.docx`.

`Phan4_abc.docx`: bỏ `orientation_valid`, `triangle_ids` khỏi bảng các bước; "ô hợp lệ" → "ô có vân (r > 0)";
`triangle_ids = [53, 38, 48]` → "Mã minutiae: 53, 38, 48".

---

## 7. Cập nhật 03/12/2026 – tìm kiếm 2 tầng: lọc bằng cosine, so chi tiết bằng đặc trưng cục bộ

Mục 5 chỉ dùng trường hướng. Thêm tầng 2 để đặc trưng cục bộ (minutiae, số vân, tam giác) tham gia xếp hạng,
**vẫn không có trọng số**:

1. Tầng 1 (như mục 5): cosine của vector trường hướng với các ảnh trong 3 cụm gần nhất → giữ **30** ảnh sim cao nhất.
2. Tầng 2: đọc `local_features` của 30 ảnh (MongoDB `{"id": {"$in": [...]}}`), căn chỉnh (thử xoay ±30°, dịch ±12 px
   theo trường hướng, tinh chỉnh bằng Hough), tính `S_minu`, `S_rc`, `S_tri`.
3. Bỏ phiếu theo hạng: sim, S_minu, S_rc, S_tri mỗi đặc trưng 1 phiếu `(n_f − hạng) / (n_f − 1)`; điểm = trung bình
   phiếu; đặc trưng không xác định được không cho phiếu ("có thì xét, không có thì thôi"); bằng điểm → sim cao hơn trước.
4. Kiểu vân, core, delta, góc trục căn chỉnh chỉ hiển thị, không bỏ phiếu.

| File | Nội dung |
|---|---|
| `src/fingerprint_extractor/search.py` | `SearchConfig(fusion="tiered" \| "cosine", n_candidates=30, align_*)`; `_tier2`; `FeatureStore.load_local` (MongoDB `$in`, JSON); `Candidate.sim / tier1_rank / values / votes / n_votes / n_pairs`; trace `tier1`, `tier2`, `timing_ms` |
| `src/fingerprint_extractor/matching.py` | Thêm `triangle_shape_score` (so hình dạng: cùng loại 3 đỉnh, 3 cạnh lệch ≤ 2 px; đối xứng, ≤ 1) và `rank_fusion` (bỏ phiếu theo hạng, bỏ qua giá trị thiếu); `orientation_arrays` trả `(theta, rel)` |
| `scripts/search.py`, `app.py` | Hiện điểm, hạng ở tầng 1, giá trị sim / S_minu / S_rc / S_tri và phiếu; `--fusion cosine` để chỉ chạy tầng 1 |
| `scripts/evaluate.py` | Viết lại: so "2 tầng, theo cụm" / "2 tầng, toàn bộ" / "chỉ tầng 1"; bỏ tiêu chí cùng tay / cùng ngón; ghi `output/evaluation/evaluation.json` (không ghi vào `output/*.json` nữa vì thư mục đó là dữ liệu đặc trưng, bị `import_mongodb.py` và `JsonFeatureStore` đọc) |
| `tests/test_rank_fusion.py` (mới) | 5 test: bỏ phiếu không trọng số, bỏ qua đặc trưng thiếu, `triangle_shape_score`, đặc trưng tổng thể khác chỉ hiển thị, tầng 2 xếp lại theo đặc trưng cục bộ |
| `tests/test_cluster_search.py` | Test cosine dùng `fusion="cosine"` |
| `README.md` | Viết lại mục 5 (thuật toán 2 tầng), ví dụ lệnh tìm kiếm, bảng đánh giá |

Không đổi dữ liệu trên MongoDB: tầng 2 chỉ đọc `local_features` đã có.

Kết quả (`python scripts/evaluate.py`, 1050 ảnh; README mục 5): ảnh có sẵn tự đứng hạng 1 100%; ảnh CSDL bị biến đổi
nằm trong top 5: xoay ≤ 5° 95% (chỉ tầng 1: 80%), xoay 6–15° 55% (40%); hạng 1: 57% (68%) và 40% (28%);
thời gian tìm 144 ms/truy vấn (chỉ tầng 1: 1 ms), cộng trích đặc trưng ≈ 115 ms.

Test: 36 đạt / 3 bỏ qua.

`Phan4_abc.docx` (bản trước khi sửa: `Phan4_abc_before_tier.docx` trong thư mục tạm): Hình 4.1 vẽ lại với tầng 1 / tầng 2;
Bảng 4.1 thêm khối M8 (tầng 2), đổi M8 Hiển thị → M9, M9 Phân cụm → M10; giai đoạn 2 viết lại bước 4–7 (công thức
S_minu, S_rc, S_tri, phiếu); 4b thêm 4b.5 (tầng 2, Hình 4.7, Bảng 4.10) và 4b.6 (bỏ phiếu, Bảng 4.11), Hình 4.8–4.9 và
Bảng 4.12 theo kết quả mới; 4c viết lại theo `output/evaluation/evaluation.json`, bỏ tiêu chí cùng tay / cùng ngón.
