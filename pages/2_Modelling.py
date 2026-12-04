
import streamlit as st
import pandas as pd
import json
from pathlib import Path

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Modelling | Employee Attrition",
    page_icon="🧠",
    layout="wide"
)

st.title("Modelling")
st.write(
    "Halaman ini menjelaskan algoritma Machine Learning, "
    "preprocessing, dan konfigurasi model yang digunakan "
    "untuk memprediksi employee attrition."
)

st.divider()

# =====================================================
# 2. RANCANGAN EKSPERIMEN
# =====================================================

st.subheader("Rancangan Eksperimen")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Algoritma", "7")

with col2:
    st.metric("Training Data", "80%")

with col3:
    st.metric("Testing Data", "20%")

st.markdown("""
Eksperimen menggunakan tujuh algoritma Supervised Learning.
Dataset dibagi menjadi training set dan testing set dengan
proporsi 80:20 menggunakan stratified sampling.

Stratifikasi digunakan untuk mempertahankan proporsi kelas
Attrition pada kedua subset data.
""")

st.markdown("""
Evaluasi model dilakukan menggunakan stratified 5-fold
cross-validation. Hyperparameter tuning dilakukan pada data
training untuk memperoleh konfigurasi model yang lebih baik.
Data testing digunakan untuk evaluasi akhir.
""")

st.info(
    "Data testing tidak digunakan untuk memilih hyperparameter "
    "maupun menentukan threshold optimal."
)

# =====================================================
# 3. ALGORITMA
# =====================================================

st.subheader("Algoritma yang Digunakan")

models = [
    {
        "Model": "Dummy Classifier",
        "Kategori": "Baseline",
        "Deskripsi": "Model pembanding untuk mengetahui performa "
                     "dasar klasifikasi."
    },
    {
        "Model": "Logistic Regression",
        "Kategori": "Linear Classification",
        "Deskripsi": "Mengestimasi probabilitas kelas menggunakan "
                     "fungsi logistik."
    },
    {
        "Model": "Decision Tree",
        "Kategori": "Tree-Based",
        "Deskripsi": "Membentuk aturan keputusan berdasarkan "
                     "pemisahan fitur."
    },
    {
        "Model": "Random Forest",
        "Kategori": "Ensemble Learning",
        "Deskripsi": "Menggabungkan sejumlah decision tree "
                     "untuk menghasilkan prediksi."
    },
    {
        "Model": "Extra Trees",
        "Kategori": "Ensemble Learning",
        "Deskripsi": "Ensemble pohon keputusan dengan "
                     "randomisasi pemilihan split."
    },
    {
        "Model": "SVM RBF",
        "Kategori": "Kernel-Based",
        "Deskripsi": "Menggunakan RBF kernel untuk menangani "
                     "pola hubungan nonlinier."
    },
    {
        "Model": "Linear SVM",
        "Kategori": "Linear Classification",
        "Deskripsi": "Menggunakan hyperplane linear untuk "
                     "memisahkan kelas."
    }
]

model_df = pd.DataFrame(models)

st.dataframe(
    model_df,
    use_container_width=True,
    hide_index=True
)

# =====================================================
# 4. PREPROCESSING
# =====================================================

st.subheader("Preprocessing Data")

st.markdown("""
Tahapan preprocessing yang digunakan dalam penelitian:

1. Memisahkan variabel target Attrition dari fitur prediktor.
2. Menghapus EmployeeCount, Over18, StandardHours karena
   merupakan fitur konstan.
3. Menghapus EmployeeNumber karena merupakan identifier.
4. Memisahkan fitur numerik dan kategorikal.
5. Melakukan standardisasi fitur numerik untuk algoritma
   yang memerlukan penyesuaian skala.
6. Melakukan encoding fitur kategorikal.
7. Membagi data menggunakan stratified train-test split.
8. Menerapkan preprocessing melalui pipeline yang dipelajari
   dari data training.
""")

st.info(
    "Pipeline preprocessing membantu menjaga konsistensi "
    "transformasi dan mencegah data leakage."
)

# =====================================================
# 5. MODEL DEPLOYMENT
# =====================================================

st.subheader("Model Deployment")

st.markdown("""
Dua model dipilih untuk diintegrasikan ke aplikasi berdasarkan
hasil eksperimen dan kebutuhan prediksi:

- **SVM RBF:** memiliki ROC-AUC tertinggi pada evaluasi
  threshold standar.
- **Random Forest:** dipilih sebagai alternatif ketika
  prioritas utama adalah meningkatkan deteksi kasus attrition.
""")

threshold_df = pd.DataFrame({
    "Model": ["SVM RBF", "Random Forest"],
    "Threshold Deployment": [0.16, 0.18],
    "Tujuan": [
        "Identifikasi pola attrition",
        "Memprioritaskan deteksi kasus attrition"
    ]
})

st.dataframe(
    threshold_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Threshold ditentukan melalui optimasi F2-score menggunakan "
    "prediksi out-of-fold pada data training."
)

# =====================================================
# 6. PEMERIKSAAN FILE MODEL
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "attrition_models.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

col1, col2 = st.columns(2)

with col1:
    if MODEL_PATH.exists():
        st.success("File model ditemukan.")
        st.write(f"Nama file: `{MODEL_PATH.name}`")
        st.write(
            f"Ukuran: {MODEL_PATH.stat().st_size / 1024:.2f} KB"
        )
    else:
        st.error("File attrition_models.joblib tidak ditemukan.")

with col2:
    if METADATA_PATH.exists():
        st.success("File metadata ditemukan.")
        st.write(f"Nama file: `{METADATA_PATH.name}`")
    else:
        st.warning("File metadata.json tidak ditemukan.")

# =====================================================
# 7. INFORMASI METADATA
# =====================================================

if METADATA_PATH.exists():

    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        st.subheader("Informasi Metadata Model")

        # Tampilkan metadata sebagai informasi terstruktur
        feature_names = metadata.get("feature_names", [])

        if isinstance(feature_names, list):
            st.metric("Jumlah Fitur Model", len(feature_names))

        if "target" in metadata:
            st.write("Target:", metadata["target"])

        if "random_state" in metadata:
            st.write("Random State:", metadata["random_state"])

        if "sklearn_version" in metadata:
            st.write(
                "Scikit-learn Version:",
                metadata["sklearn_version"]
            )

        with st.expander("Lihat metadata lengkap"):
            st.json(metadata)

    except Exception as e:
        st.warning(f"Metadata tidak dapat dibaca: {e}")

# =====================================================
# 8. RINGKASAN
# =====================================================

st.divider()

st.subheader("Ringkasan")

st.markdown("""
Penelitian membandingkan tujuh algoritma klasifikasi untuk
memprediksi employee attrition. Evaluasi mempertimbangkan
Accuracy, Precision, Recall, F1-score, ROC-AUC, dan
Average Precision karena distribusi kelas target tidak seimbang.

Berdasarkan hasil eksperimen, SVM RBF dan Random Forest
diintegrasikan ke dalam aplikasi. Keduanya menggunakan
threshold deployment yang berbeda sesuai dengan tujuan
prediksi dan pertimbangan evaluasi model.
""")
