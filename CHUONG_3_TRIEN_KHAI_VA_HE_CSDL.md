# CHƯƠNG 3. TRIỂN KHAI TRÍCH RÚT ĐẶC TRƯNG VÀ XÂY DỰNG HỆ CƠ SỞ DỮ LIỆU QUẢN TRỊ

## 3.1. Triển khai trích rút đặc trưng

### a) Công cụ, môi trường và cấu trúc mã nguồn

Hệ thống sử dụng **Python 3.12** và công cụ quản lý môi trường **`uv`**, kết hợp các thư viện sau:
- **NumPy**: tính toán ma trận ảnh, tích lũy góc kép và ma trận khoảng cách k-NN.
- **OpenCV (`opencv-python-headless`)**: tích chập Sobel, cân bằng sáng CLAHE, lọc Gabor, phép toán hình thái học và tìm thành phần liên thông.
- **SciPy**: làm mượt Gaussian, tìm đỉnh chu kỳ đường vân (`find_peaks`) và lấp lỗ vùng nhị phân (`binary_fill_holes`).
- **Pillow**: đọc tệp ảnh đầu vào (BMP/PNG/JPG) và chuyển về ảnh mức xám.
- **PyMongo** (kèm `dnspython`): kết nối, nạp dữ liệu và truy vấn MongoDB (local hoặc Atlas).
- **pytest**: kiểm thử tự động các thuật toán trích xuất, CLI và thao tác MongoDB.

Cấu trúc mã nguồn chia thành 3 nhóm chức năng chính:
- **Nhóm trích rút đặc trưng**: gồm cấu hình ngưỡng (`config.py`), tiền xử lý (`preprocessing.py`), 7 module trích rút tương ứng 7 thuộc tính ở Chương 2 (`orientation.py`, `singular_points.py`, `pattern_classifier.py`, `alignment.py`, `minutiae.py`, `triangles.py`, `ridge_count.py`), pipeline điều phối (`pipeline.py`), mô hình xuất JSON (`models.py`) và giao diện chạy (`cli.py`, `extract.py`).
- **Nhóm quản trị CSDL MongoDB**: script nạp dữ liệu (`import_mongodb.py`) và script đọc/truy xuất (`read_mongodb.py`).
- **Nhóm kiểm thử**: kiểm thử thuật toán, kiểm thử CLI/dữ liệu mẫu và kiểm thử thao tác MongoDB.

### b) Phần xử lý thực tế bổ sung so với Chương 2

Chương 2 chỉ trình bày công thức và quy trình số hóa lý thuyết. Để chạy ổn định trên ảnh thật kích thước `96 × 103`, mã nguồn bổ sung bước **tiền xử lý** và một số **tinh chỉnh kỹ thuật**:

1. **Tiền xử lý ảnh trước khi trích rút**:
   - Bù viền đen/xám nhân tạo ở mép ảnh bằng `BORDER_REPLICATE` để khử gradient giả mà không làm lệch tọa độ.
   - Phân đoạn vùng tiền cảnh vân tay (`ROI`) bằng phương sai cục bộ và hình thái học; xói mòn `4` px vào trong để tránh sinh điểm kết thúc giả ở mép ảnh.
   - Tăng cường tương phản bằng CLAHE, ước lượng chu kỳ đường vân và lọc qua ngân hàng 16 bộ lọc Gabor trước khi nhị phân hóa và làm mảnh.

2. **Tinh chỉnh thực tế trên từng thuật toán**:

| Thuộc tính Chương 2 | Module cài đặt | Tinh chỉnh thực tế khi triển khai |
|---|---|---|
| Trường hướng đường vân | `orientation.py` | Lọc khối nền (`roi_cov >= 0.30`, năng lượng $> 10^{-3}$) và làm mượt Gaussian ($\sigma = 0.85$) để vùng nền không làm lệch hướng biên. |
| Điểm đặc biệt (Core, Delta) | `singular_points.py` | Dùng dung sai `±0.15` cho chỉ số Poincaré và gom cụm các ô kỳ dị kề nhau trong bán kính `1.5` khối. |
| Kiểu hình dạng vân | `pattern_classifier.py` | Kiểm tra thêm vòng ngoài $R = 2$ (16 ô) cho vân xoáy; vẫn nhận vân quai (`1`) khi có Core $+1/2$ dù Delta bị cắt ra ngoài khung `96 × 103`. |
| Góc trục căn chỉnh | `alignment.py` | Tự động tìm 3 điểm vòm trên $(A, B, C)$ phục vụ Trường hợp 2, 3, 4; tính phân giác $\angle AOB$ bằng cộng vector đơn vị để tránh lỗi nhảy nhánh góc. |
| Điểm đặc trưng (Minutiae) | `minutiae.py` | Tỉa nhánh gai nhiễu $\le 3$ px và gộp các điểm trùng cùng loại nằm gần nhau $\le 3.5$ px sau khi làm mảnh Zhang-Suen. |
| Tam giác k-NN | `triangles.py` | Bỏ qua bộ 3 thẳng hàng có diện tích $< 1.0\text{ px}^2$ trước khi đóng gói vector 9 thành phần. |
| Đếm đường vân (Ridge Count) | `ridge_count.py` | Mặc định xét `k = 5` hàng xóm gần nhất; gán `null` nếu tỷ lệ đoạn nối nằm trong vùng vân hợp lệ $< 0.85$. |

### c) Chuẩn hóa thuộc tính xuất JSON theo đúng "Kết quả đầu ra:" của Chương 2

File JSON kết quả được tinh gọn để **chỉ xuất đúng 7 thuộc tính nằm trong phần *"Kết quả đầu ra:"* cuối mỗi mục ở Chương 2** (không đưa thông tin đường dẫn, kích thước ảnh, tên file hay các ma trận/nhãn phụ trợ vào JSON):

| Thuộc tính JSON | Ánh xạ từ phần *"Kết quả đầu ra:"* trong Chương 2 |
|---|---|
| `global_features.orientation_field` | **2.1.a**: Ma trận Trường hướng kích thước `12 × 12` lưu 144 giá trị góc nghiêng $\theta_{i,j} \in [0^\circ, 180^\circ)$. |
| `global_features.singular_points` | **2.1.b**: Cấu trúc lưu 2 tọa độ `core = [x_core, y_core]` hoặc `null`, `delta = [x_delta, y_delta]` hoặc `null`. |
| `global_features.pattern_class` | **2.1.c**: 1 nhãn số nguyên thuộc `{0, 1, 2}` (hoặc `null` khi không đủ điều kiện trích xuất). |
| `global_features.alignment_axis` | **2.1.d**: 1 giá trị thực (`float`) biểu diễn góc nghiêng trục căn chỉnh theo độ (hoặc `null`). |
| `local_features.minutiae` | **2.2.a**: Danh sách các bộ ba số nguyên `[xi, yi, ti]` (`0`: kết thúc, `1`: rẽ nhánh). |
| `local_features.triangles` | **2.2.b**: Danh sách các véc-tơ 9 thành phần `[d1, d2, d3, α1, α2, α3, t1, t2, t3]`. |
| `local_features.ridge_counts` | **2.2.c**: Danh sách các bộ `[i, j, n]` (mã 2 điểm đặc trưng và số đường vân cắt qua, hoặc `null` nếu vùng giữa không đủ rõ). |

### d) Cách chạy và kết quả thực tế

- **Cách chạy**: dán đường dẫn ảnh vào biến `IMAGE_PATH` rồi chạy `extract.py` (hoặc chạy qua CLI `fp-extract`), chương trình tự động xuất ra trực tiếp file `<tên_ảnh>.json` theo đúng bảng cấu trúc trên.
- **Ví dụ kết quả trích xuất trên 1 ảnh mẫu (`114__F_Left_index_finger.BMP`)**:
  - `orientation_field`: ma trận `12 × 12` (144 giá trị góc độ).
  - `singular_points`: `core = [52, 60]`, `delta = [60, 84]`.
  - `pattern_class`: `1` (Vân quai).
  - `alignment_axis`: `71.5651` độ.
  - `minutiae`: `62` điểm (ví dụ `[54, 15, 0]`).
  - `triangles`: `62` vector 9 thành phần (ví dụ `[5.831, 6.3246, 7.6158, 48.3665, 54.1623, 77.4712, 0, 0, 0]`).
  - `ridge_counts`: `310` cặp `[i, j, n]` (ví dụ `[1, 3, 1]`).
- **Thống kê thực tế trên toàn bộ 1.050 ảnh**:
  - `1.050 / 1.050` ảnh trích xuất thành công (`0` ảnh bị `pattern_class = null`).
  - `core = null`: `426` ảnh (`418` vân cung không có tâm và `8` ảnh có tâm rơi ra ngoài mép khung).
  - `delta = null`: `996` ảnh (do đa số điểm Delta nằm ngoài vùng cắt `96 × 103`).
  - `alignment_axis = null`: `2` ảnh.
  - `ridge_count = null`: `24 / 335.545` cặp điểm do đoạn nối đi ra ngoài vùng vân hợp lệ.
  - Thời gian trích rút hàng loạt toàn bộ 1.050 ảnh vào khoảng hơn 2 phút.

---

## 3.2. Hệ CSDL quản trị đặc trưng (MongoDB)

### a) Kiến trúc lưu trữ và lý do chọn MongoDB

- **Lý do chọn MongoDB thay vì SQL**: dữ liệu trích xuất của mỗi ảnh gồm ma trận `12 × 12` kết hợp với 3 danh sách biến thiên độ dài (`minutiae`, `triangles`, `ridge_counts`). Nếu dùng CSDL quan hệ phải tách thành 5–6 bảng liên kết và thực hiện nhiều phép `JOIN` khi đọc; MongoDB cho phép lưu trọn bộ đặc trưng của 1 ảnh vào **1 document tự chứa**, hỗ trợ giá trị `null` tự nhiên và đọc/ghi nguyên khối nhanh.
- **Tổ chức lưu trữ**:
  - **Database**: `fingerprint_db`
  - **Collection**: `fingerprints`
  - **Cấu trúc Document**: gồm `_id` (khóa chính `ObjectId` do MongoDB tự sinh), `id` (tên ảnh duy nhất làm khóa nghiệp vụ), `url` (đường dẫn tới ảnh gốc trên CDN để hiển thị/truy xuất — chỉ lưu trong MongoDB, không có trong JSON trích rút ở mục 3.1), `global_features` (`orientation_field`, `singular_points`, `pattern_class`, `alignment_axis`) và `local_features` (`minutiae`, `triangles`, `ridge_counts`).

```json
{
  "_id": "ObjectId('...')",
  "id": "114__F_Left_index_finger",
  "url": "https://cdn.jsdelivr.net/gh/leduckien25/SOCOFing_Filtered_3000@main/114__F_Left_index_finger.BMP",
  "global_features": {
    "orientation_field": [["... (12x12)"]],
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

### b) Thiết kế Index tối ưu truy vấn

Ngoài index mặc định `_id_`, collection tạo thêm **2 chỉ mục B-Tree**:
1. **`idx_id_unique`** (trên `id`, `unique=True`): chống trùng bản ghi khi nạp lại và tra cứu nhanh 1 ảnh theo mã định danh.
2. **`idx_pattern_class`** (trên `global_features.pattern_class`): khoanh vùng nhanh ứng viên cùng kiểu vân (`0`, `1`, `2`, `null`) ở tầng lọc thô mà không phải quét toàn bộ collection.

**Lập luận thiết kế**:
- Không đánh Multikey Index trực tiếp lên các mảng lớn (`minutiae`, `triangles`, `ridge_counts`) để tránh phình dung lượng index và làm chậm thao tác ghi.
- Không đánh index cứng lên `alignment_axis` vì khi ảnh truy vấn bị xoay tự do, góc trục căn chỉnh giữa hai ảnh cùng ngón sẽ lệch nhau theo góc xoay; trường này dùng để tính góc bù xoay khi đối sánh thay vì lọc khoảng cứng.

### c) Chức năng quản trị dữ liệu (ETL & CRUD)

- **Nạp và cập nhật dữ liệu (`import_mongodb.py`)**:
  - Kiểm tra cấu trúc hợp lệ của từng file JSON trước khi ghi (`--dry-run` để kiểm thử), tự động gắn thêm `id` và `url` ảnh gốc vào document khi lưu vào MongoDB.
  - Nạp theo lô (`batch_size = 200`) bằng `bulk_write` kết hợp upsert `ReplaceOne` theo `id` để chạy lại nhiều lần không trùng bản ghi; hỗ trợ `--drop` để làm sạch collection khi nạp lại.
  - Bảo mật chuỗi kết nối qua biến môi trường hoặc tệp cấu hình `.env` (che mật khẩu khi in log).
- **Đọc và truy xuất dữ liệu (`read_mongodb.py`)**:
  - Tra cứu 1 bản ghi theo `--id` hoặc đọc theo lô với `--limit` (`0` để lấy toàn bộ).
  - Ẩn `_id` nội bộ (`{"_id": 0}`) khi xuất dữ liệu JSON sạch.

### d) Định hướng khai thác tìm kiếm tương đồng và Kiểm thử

- **Truy vấn tìm kiếm tương đồng 2 tầng**:
  1. *Tầng 1 (Lọc thô trên MongoDB)*: dùng `idx_pattern_class` lấy tập ứng viên cùng kiểu vân (kèm nhóm `pattern_class = null` để không bỏ sót ảnh mờ).
  2. *Tầng 2 (Đối sánh tinh)*: dùng `alignment_axis` để xoay căn chỉnh `orientation_field` và `minutiae`, đối sánh các vector 9 thành phần trong `triangles` và kiểm chứng bằng tọa độ `minutiae` cùng chỉ số `ridge_counts` để xếp hạng kết quả.
- **Kiểm thử tự động (`pytest`)**: toàn bộ **14/14** test case đều đạt (`PASSED`), bao gồm kiểm chứng toán học 7 thuật toán trích xuất, kiểm tra cấu trúc JSON đầu ra trên 7 ảnh mẫu thực tế, kiểm thử chạy đơn lẻ, và kiểm thử luồng nạp/đọc MongoDB bằng client giả lập.
