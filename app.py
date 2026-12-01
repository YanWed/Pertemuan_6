"""
Demo Object Detection dengan YOLOv8 Nano + Streamlit
Pertemuan 6 - Deployment

Model: yolov8n.pt (pretrained COCO, 80 kelas) -> TANPA training.
Jalankan:  streamlit run app.py
"""

from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------
st.set_page_config(page_title="Deteksi Objek YOLOv8", page_icon="🔍", layout="wide")
st.title("🔍 Deteksi Objek dengan YOLOv8 Nano")
st.caption(
    "Model pretrained COCO: langsung pakai tanpa training. "
    "Upload gambar atau ambil foto, lalu lihat objek apa saja yang ditemukan."
)


# ------------------------------------------------------------
# LANGKAH 1 - Muat model (sekali saja)
# @st.cache_resource -> model tidak dimuat ulang setiap kali script rerun.
# File yolov8n.pt (~6 MB) otomatis diunduh saat pertama kali dipakai.
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()
NAMA_KELAS = model.names  # dict {0: 'person', 1: 'bicycle', ...}


# ------------------------------------------------------------
# LANGKAH 2 - Pengaturan di sidebar (widget Streamlit)
# ------------------------------------------------------------
st.sidebar.header("⚙️ Pengaturan")

sumber = st.sidebar.radio("Sumber gambar", ["Upload gambar", "Kamera"])

conf = st.sidebar.slider(
    "Confidence minimum", min_value=0.05, max_value=1.0, value=0.25, step=0.05,
    help="Objek dengan keyakinan di bawah nilai ini tidak ditampilkan.",
)
iou = st.sidebar.slider(
    "IoU threshold", min_value=0.1, max_value=1.0, value=0.45, step=0.05,
    help="Mengatur seberapa banyak kotak yang saling tumpang tindih dibuang (NMS).",
)

kelas_dipilih = st.sidebar.multiselect(
    "Hanya deteksi kelas (kosongkan = semua)",
    options=list(NAMA_KELAS.values()),
)
# Ubah nama kelas -> id kelas, karena YOLO menerima angka
id_kelas = [i for i, nama in NAMA_KELAS.items() if nama in kelas_dipilih] or None

with st.sidebar.expander(f"Daftar {len(NAMA_KELAS)} kelas yang dikenali"):
    st.write(", ".join(NAMA_KELAS.values()))


# ------------------------------------------------------------
# LANGKAH 3 - Input gambar dari user
# ------------------------------------------------------------
if sumber == "Upload gambar":
    file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Ambil foto")

if file is None:
    st.info("👆 Silakan upload gambar atau ambil foto terlebih dahulu.")
    st.stop()

img = Image.open(file).convert("RGB")


# ------------------------------------------------------------
# LANGKAH 4 - Prediksi
# Tidak perlu resize/normalisasi manual: YOLO melakukannya sendiri.
# ------------------------------------------------------------
with st.spinner("Mendeteksi objek..."):
    hasil = model.predict(img, conf=conf, iou=iou, classes=id_kelas, verbose=False)[0]


# ------------------------------------------------------------
# LANGKAH 5 - Tampilkan hasil
# ------------------------------------------------------------
kol_kiri, kol_kanan = st.columns(2)
with kol_kiri:
    st.subheader("Gambar asli")
    st.image(img, width="stretch")
with kol_kanan:
    st.subheader("Hasil deteksi")
    gambar_box = hasil.plot()[:, :, ::-1]  # plot() menghasilkan BGR -> ubah ke RGB
    st.image(gambar_box, width="stretch")

jumlah = len(hasil.boxes)
if jumlah == 0:
    st.warning("Tidak ada objek terdeteksi. Coba turunkan nilai confidence.")
    st.stop()

st.success(f"Terdeteksi {jumlah} objek")

# Ambil detail setiap kotak: kelas, confidence, koordinat
baris = []
for box in hasil.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    baris.append({
        "Kelas": NAMA_KELAS[int(box.cls)],
        "Confidence": round(float(box.conf), 3),
        "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
    })
df = pd.DataFrame(baris).sort_values("Confidence", ascending=False)

kol_a, kol_b = st.columns([1, 2])
with kol_a:
    st.subheader("Jumlah per kelas")
    hitung = Counter(df["Kelas"])
    st.dataframe(
        pd.DataFrame(hitung.most_common(), columns=["Kelas", "Jumlah"]),
        hide_index=True, width="stretch",
    )
with kol_b:
    st.subheader("Detail setiap objek")
    st.dataframe(df, hide_index=True, width="stretch")