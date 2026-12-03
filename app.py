"""Giao diện tìm kiếm vân tay: chọn 1 ảnh → hiện 5 ảnh giống nhất, xếp giảm dần.

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from fingerprint_extractor.search import FingerprintSearchEngine, MongoFeatureStore  # noqa: E402
from read_mongodb import get_uri  # noqa: E402

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# Thư mục chứa 1050 ảnh đã lưu đặc trưng trong CSDL (để hiển thị ảnh kết quả)
DB_IMAGE_DIR_CANDIDATES = [
    ROOT_DIR / "Fingerprint_Req1_1050",
    ROOT_DIR.parent.parent / "Fingerprint_Req1_RoNet",
]
# Thư mục gợi ý để chọn ảnh đầu vào
QUERY_DIR_DEFAULT = ROOT_DIR.parent.parent / "SOCOFing_Filtered_3000"

st.set_page_config(page_title="Tìm kiếm vân tay", layout="wide")


@st.cache_resource(show_spinner="Đang nạp đặc trưng từ MongoDB...")
def get_engine() -> FingerprintSearchEngine:
    """Đọc đặc trưng từ MongoDB một lần, các lần tìm sau dùng lại."""
    return FingerprintSearchEngine(MongoFeatureStore(get_uri()))


def to_gray_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.uint8)


def show(img: Image.Image, caption: str, width: int) -> None:
    # Ảnh gốc chỉ 96x103 px -> phóng to kiểu "nearest" để nhìn rõ đường vân
    h = int(width * img.height / img.width)
    st.image(img.convert("L").resize((width, h), Image.NEAREST), caption=caption)


# ------------------------------------------------------------------ thanh bên
with st.sidebar:
    st.header("Cài đặt")
    default_db_dir = next((d for d in DB_IMAGE_DIR_CANDIDATES if d.is_dir()), DB_IMAGE_DIR_CANDIDATES[-1])
    db_dir = Path(st.text_input("Thư mục ảnh trong CSDL", str(default_db_dir)))

# ------------------------------------------------------------------ chọn ảnh
st.title("Tìm kiếm ảnh vân tay")
st.write("Chọn 1 ảnh vân tay → hệ thống trả về **5 ảnh giống nhất**, xếp giảm dần theo độ tương đồng.")

tab_upload, tab_folder = st.tabs(["Tải ảnh lên", "Chọn từ thư mục"])
query_img: Image.Image | None = None
query_name = ""

with tab_upload:
    up = st.file_uploader("Kéo thả hoặc chọn ảnh", type=[e.strip(".") for e in IMAGE_EXTS])
    if up is not None:
        query_img, query_name = Image.open(up), up.name

with tab_folder:
    folder = Path(st.text_input("Thư mục ảnh", str(QUERY_DIR_DEFAULT)))
    if folder.is_dir():
        files = sorted(f.name for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        pick = st.selectbox(f"Chọn ảnh ({len(files)} ảnh)", ["— chọn —", *files])
        if pick != "— chọn —" and up is None:
            query_img, query_name = Image.open(folder / pick), pick
    else:
        st.warning("Không tìm thấy thư mục này.")

if query_img is None:
    st.info("Hãy chọn một ảnh để bắt đầu.")
    st.stop()

# ------------------------------------------------------------------ tìm kiếm
left, right = st.columns([1, 4])
with left:
    st.subheader("Ảnh đầu vào")
    show(query_img, query_name, 200)

try:
    engine = get_engine()
except Exception as exc:  # ví dụ: không kết nối được MongoDB Atlas
    st.error(f"Không kết nối được MongoDB: {exc}")
    st.stop()

with st.spinner("Đang tìm kiếm..."):
    result = engine.search(to_gray_array(query_img), with_trace=False)

with right:
    st.subheader("5 ảnh giống nhất (độ tương đồng giảm dần)")
    st.caption("Tầng 1 (tổng thể): cosine giữa vector trường hướng [r·cos 2θ, r·sin 2θ] với các ảnh của 3 cụm gần nhất "
               "→ 30 ứng viên. Tầng 2 (chi tiết): so minutiae (S_minu), số vân (S_rc), tam giác (S_tri); trường hướng, "
               "minutiae, số vân, tam giác mỗi đặc trưng 1 phiếu. Độ tương đồng = trung bình phiếu (0–1).")
    if result.clusters:
        cl = result.clusters
        st.caption(f"Tìm theo cụm: dò {len(cl['probed'])}/{cl['k']} cụm gần nhất "
                   f"(cụm {', '.join(str(x) for x in cl['probed'])}), so với {cl['n_searched']}/{cl['n_total']} ảnh.")
    else:
        st.caption(f"So với toàn bộ CSDL ({engine.cluster_note}).")
    cols = st.columns(5)
    for col, c in zip(cols, result.results):
        with col:
            path = db_dir / c.path
            st.markdown(f"**Hạng {c.rank}**")
            label = f"Độ tương đồng: {c.score:.3f}" + ("" if c.cluster_id is None else f" · cụm {c.cluster_id}")
            if c.votes:
                v = c.values
                fmt = lambda x, f: "–" if x is None else f.format(x)  # noqa: E731
                label += (f"\nsim {fmt(v.get('orientation'), '{:.3f}')} · S_minu {fmt(v.get('minutiae'), '{:.3f}')}"
                          f" · S_rc {fmt(v.get('ridge_count'), '{:.3f}')} · S_tri {fmt(v.get('triangles'), '{:.3f}')}")
            if path.is_file():
                show(Image.open(path), f"{c.path}\n{label}", 160)
            else:
                st.warning(f"Không thấy file ảnh {c.path} trong thư mục ảnh CSDL")
                st.caption(label)
