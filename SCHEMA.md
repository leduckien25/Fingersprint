# Đặc tả JSON Đầu ra & Cấu trúc Lưu trữ MongoDB

Tài liệu tóm tắt cấu trúc JSON trích xuất từ 1 ảnh vân tay (bám sát phần **Kết quả đầu ra** trong [CSDLDPT03 (1).docx](file:///d:/Workspace/python/csdldpt/CSDLDPT03%20(1).docx)) và cách dữ liệu được lưu trữ trên **MongoDB**.

---

## 1. Cấu trúc JSON xuất ra ([models.py](file:///d:/Workspace/python/csdldpt/src/fingerprint_extractor/models.py#L136-L168))

Mỗi ảnh vân tay đầu vào xuất ra 1 file `<tên_ảnh>.json` gồm 2 nhánh chính `global_features` và `local_features`:

```json
{
  "global_features": {
    "orientation_field": [
      [141.0319, 132.7649, "... (12x12 góc độ trong [0, 180))"]
    ],
    "orientation_reliability": [
      [0.0, 0.5789, "... (12x12 độ tin cậy trong [0, 1], ô nền = 0)"]
    ],
    "singular_points": {
      "core": [52, 60],
      "delta": [60, 84]
    },
    "pattern_class": 1,
    "alignment_axis": 71.5651
  },
  "local_features": {
    "minutiae": [
      [54, 15, 0],
      [41, 16, 1]
    ],
    "triangles": [
      [5.831, 6.3246, 7.6158, 48.3665, 54.1623, 77.4712, 0, 0, 0]
    ],
    "ridge_counts": [
      [1, 3, 1]
    ]
  }
}
```

### Bảng ánh xạ theo từng mục "Kết quả đầu ra" trong tài liệu

| Trường JSON | Kết quả đầu ra trong `CSDLDPT03` | Kiểu dữ liệu / Miền giá trị | Có thể `null`? |
|---|---|---|---|
| `global_features.orientation_field` | Ma trận trường hướng `12 × 12` (144 góc nghiêng $\theta_{i,j}$) | Mảng `12 × 12` số thực `[0, 180)` (độ) | Không |
| `global_features.orientation_reliability` | *(thêm cho Phần 4 – không có trong mục Kết quả đầu ra)* Độ tin cậy r của 144 ô, ô nền r = 0 | Mảng `12 × 12` số thực `[0, 1]` | Không |
| `global_features.singular_points.core` | Tọa độ điểm Core `(x_core, y_core)` hoặc `NULL` | `[x, y]` (số nguyên pixel) hoặc `null` | Có |
| `global_features.singular_points.delta` | Tọa độ điểm Delta `(x_delta, y_delta)` hoặc `NULL` | `[x, y]` (số nguyên pixel) hoặc `null` | Có |
| `global_features.pattern_class` | Nhãn kiểu vân nguyên `{0, 1, 2}` | `0` (Cung), `1` (Quai), `2` (Xoáy), hoặc `null` | Có |
| `global_features.alignment_axis` | 1 giá trị thực góc trục căn chỉnh (độ) | Số thực `[0, 180)` hoặc `null` | Có |
| `local_features.minutiae` | Danh sách bộ ba `(x_i, y_i, t_i)` | Danh sách `[x, y, t]` (`t = 0` kết thúc, `1` rẽ nhánh) | Không (mảng) |
| `local_features.triangles` | Danh sách vector 9 thành phần `(d1, d2, d3, α1, α2, α3, t_i, t_{i1}, t_{i2})` | Danh sách mảng 9 số (3 cạnh tăng dần, 3 góc đối diện, 3 loại đỉnh) | Không (mảng) |
| `local_features.ridge_counts` | Danh sách bộ `(i, j, n)` | Danh sách `[i, j, n]` (`i, j` là mã 1-based trong `minutiae`, `n >= 0` hoặc `null`) | `n` có thể `null` |

---

## 2. Cấu trúc lưu trữ trên MongoDB

- **Database**: `fingerprint_db`
- **Collection**: `fingerprints`

### Cấu trúc 1 Document trong collection ([import_mongodb.py](file:///d:/Workspace/python/csdldpt/scripts/import_mongodb.py#L78-L89))

Khi import bằng `import_mongodb.py`, script đọc các file `.json`, giữ nguyên `global_features` và `local_features`, đồng thời tự gán thêm trường `id` từ tên file và `url` ảnh gốc (chỉ lưu trong DB, không nằm trong JSON trích rút) để quản trị & đối chiếu; MongoDB tự sinh thêm `_id` nội bộ:

```json
{
  "_id": "ObjectId('...')",
  "id": "114__F_Left_index_finger",
  "url": "https://cdn.jsdelivr.net/gh/leduckien25/SOCOFing_Filtered_3000@main/114__F_Left_index_finger.BMP",
  "global_features": {
    "orientation_field": [["..."]],
    "orientation_reliability": [["..."]],
    "singular_points": { "core": [52, 60], "delta": [60, 84] },
    "pattern_class": 1,
    "alignment_axis": 71.5651
  },
  "local_features": {
    "minutiae": [[54, 15, 0]],
    "triangles": [[5.831, 6.3246, 7.6158, 48.3665, 54.1623, 77.4712, 0, 0, 0]],
    "ridge_counts": [[1, 3, 1]]
  }
}
```

### Các Index trên collection ([import_mongodb.py](file:///d:/Workspace/python/csdldpt/scripts/import_mongodb.py#L93-L102))

| Tên Index | Trường | Đặc điểm | Mục đích |
|---|---|---|---|
| `_id_` | `_id` | Mặc định (Unique) | Khóa chính nội bộ của MongoDB |
| `idx_id_unique` | `id` | `unique=True` | Chống trùng lặp khi upsert (`ReplaceOne`) và đọc nhanh theo `--id` |
| `idx_pattern_class` | `global_features.pattern_class` | Tăng dần (`1`) | Lọc nhanh ứng viên theo kiểu vân (`0`, `1`, `2`, `null`) |

---

## 3. Lệnh sử dụng nhanh

```powershell
# 1. Trích xuất 1 ảnh ra JSON (paste đường dẫn vào IMAGE_PATH trong extract.py)
.venv\Scripts\python.exe extract.py

# 2. Nạp các file JSON từ output/ vào MongoDB (upsert theo id)
.venv\Scripts\python.exe scripts\import_mongodb.py

# 3. Đọc dữ liệu từ MongoDB (mặc định ẩn _id, lấy 5 bản ghi đầu)
.venv\Scripts\python.exe scripts\read_mongodb.py
.venv\Scripts\python.exe scripts\read_mongodb.py --id 114__F_Left_index_finger
```
