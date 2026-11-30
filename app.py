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
    show_detail = st.checkbox("Hiện điểm thành phần", value=False,
                              help="S_global: bộ đặc trưng tổng thể (trường hướng, kiểu vân, vị trí tâm). "
                                   "S_local: bộ đặc trưng cục bộ (minutiae, số vân, tam giác).")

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

PATTERN = {0: "cung", 1: "quai", 2: "xoáy", None: "?"}
with right:
    st.subheader("5 ảnh giống nhất (độ tương đồng giảm dần)")
    st.caption("Độ tương đồng S = 0,8·S_global + 0,2·S_local. S_global: độ khớp trường hướng (tâm vân, "
               "kiểu vân được suy ra từ trường hướng nên không cộng lần nữa). S_local: minutiae 50%, "
               "số vân 30%, tam giác 20%.")
    cols = st.columns(5)
    for col, c in zip(cols, result.results):
        with col:
            path = db_dir / c.path
            st.markdown(f"**Hạng {c.rank}**")
            label = f"Độ tương đồng: {c.score:.3f}"
            if show_detail:
                label += (f"\nS_global {c.s_global:.3f} · S_local {(c.s_local or 0):.3f}"
                          f"\nhướng {c.s_orient:.3f} · kiểu {PATTERN.get(c.pattern_class, '?')}")
            if path.is_file():
                show(Image.open(path), f"{c.path}\n{label}", 160)
            else:
                st.warning(f"Không thấy file ảnh {c.path} trong thư mục ảnh CSDL")
                st.caption(label)
