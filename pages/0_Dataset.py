
import streamlit as st
import pandas as pd
from pathlib import Path

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Dataset | Employee Attrition",
    page_icon="📁",
    layout="wide"
)

st.title("Dataset")
st.write(
    "Halaman ini menyajikan informasi mengenai dataset "
    "IBM HR Analytics Employee Attrition yang digunakan "
    "dalam penelitian."
)

st.divider()


# =====================================================
# 2. MEMUAT DATASET
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


try:
    df = load_data(DATA_PATH)

except FileNotFoundError:
    st.error("Dataset tidak ditemukan. Periksa lokasi file CSV.")
    st.stop()

except Exception as e:
    st.error(f"Terjadi kesalahan saat membaca dataset: {e}")
    st.stop()


# =====================================================
# 3. INFORMASI UMUM DATASET
# =====================================================

st.subheader("Informasi Umum Dataset")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Jumlah Observasi", f"{df.shape[0]:,}")

with col2:
    st.metric("Jumlah Variabel", f"{df.shape[1]}")

with col3:
    st.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

with col4:
    st.metric(
        "Duplikasi Baris",
        f"{df.duplicated().sum():,}"
    )


# =====================================================
# 4. SUMBER DAN DESKRIPSI DATASET
# =====================================================

st.subheader("Sumber dan Deskripsi")

st.markdown("""
**Nama dataset:** IBM HR Analytics Employee Attrition & Performance

**Sumber:** Dataset IBM HR Analytics yang tersedia melalui Kaggle.

**Objek penelitian:** Prediksi kemungkinan terjadinya employee
attrition atau keluarnya karyawan dari perusahaan.

**Karakteristik data:** Dataset benchmark sintetis yang
merepresentasikan karakteristik karyawan dan kondisi pekerjaan.
Dataset ini bukan rekaman aktual karyawan perusahaan.

**Jumlah data:** 1.470 observasi dan 35 variabel.

**Variabel target:** `Attrition`, dengan dua kategori:
- `Yes`: karyawan mengalami attrition.
- `No`: karyawan tidak mengalami attrition.
""")


# =====================================================
# 5. INFORMASI VARIABEL
# =====================================================

st.subheader("Informasi Variabel")

column_info = pd.DataFrame({
    "Nama Variabel": df.columns,
    "Tipe Data": df.dtypes.astype(str).values,
    "Jumlah Data": df.notnull().sum().values,
    "Missing Values": df.isnull().sum().values,
    "Jumlah Nilai Unik": df.nunique().values
})

st.dataframe(
    column_info,
    use_container_width=True,
    hide_index=True
)


# =====================================================
# 6. DISTRIBUSI TARGET
# =====================================================

st.subheader("Distribusi Variabel Target")

target_count = df["Attrition"].value_counts()

target_percentage = (
    df["Attrition"]
    .value_counts(normalize=True)
    .mul(100)
)

target_summary = pd.DataFrame({
    "Kategori": target_count.index,
    "Frekuensi": target_count.values,
    "Persentase (%)": target_percentage.values
})

st.dataframe(
    target_summary,
    use_container_width=True,
    hide_index=True
)


# =====================================================
# 7. PREVIEW DATASET
# =====================================================

st.subheader("Preview Dataset")

n_rows = st.slider(
    "Jumlah baris yang ditampilkan",
    min_value=5,
    max_value=50,
    value=10
)

st.dataframe(
    df.head(n_rows),
    use_container_width=True,
    hide_index=True
)


# =====================================================
# 8. KETERANGAN
# =====================================================

st.info(
    "Dataset ini menjadi sumber data untuk tahapan "
    "eksplorasi, preprocessing, pelatihan model, "
    "evaluasi, dan prediksi employee attrition."
)
