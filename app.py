
import streamlit as st
import pandas as pd
from pathlib import Path

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👥",
    layout="wide"
)

# ==========================================
# 2. MEMUAT DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

# ==========================================
# 3. JUDUL APLIKASI
# ==========================================

st.title("Employee Attrition Prediction")
st.subheader("Machine Learning Based HR Analytics")

st.write("""
Aplikasi ini digunakan untuk mengeksplorasi data karyawan
dan memprediksi kemungkinan employee attrition menggunakan
dataset IBM HR Analytics.
""")

st.divider()

# ==========================================
# 4. MEMUAT DAN MEMERIKSA DATA
# ==========================================

if DATA_PATH.exists():

    df = load_data(DATA_PATH)

    if "Attrition" not in df.columns:
        st.error("Kolom Attrition tidak ditemukan dalam dataset.")
        st.stop()

    total_employees = len(df)

    attrition_yes = (df["Attrition"] == "Yes").sum()
    attrition_no = (df["Attrition"] == "No").sum()

    attrition_rate = (
        attrition_yes / total_employees * 100
        if total_employees > 0 else 0
    )

    # ======================================
    # 5. DASHBOARD METRICS
    # ======================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Employees",
        f"{total_employees:,}"
    )

    col2.metric(
        "Attrition: Yes",
        f"{attrition_yes:,}"
    )

    col3.metric(
        "Attrition: No",
        f"{attrition_no:,}"
    )

    col4.metric(
        "Attrition Rate",
        f"{attrition_rate:.2f}%"
    )

    st.divider()

    # ======================================
    # 6. INFORMASI DATASET
    # ======================================

    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Dataset Dimensions**")
        st.write(f"Rows: {df.shape[0]:,}")
        st.write(f"Columns: {df.shape[1]:,}")

    with col2:
        st.write("**Data Quality**")
        st.write(f"Missing Values: {df.isnull().sum().sum()}")
        st.write(f"Duplicate Rows: {df.duplicated().sum()}")

    # ======================================
    # 7. DISTRIBUSI ATTRITION
    # ======================================

    st.subheader("Employee Attrition Distribution")

    distribution = (
        df["Attrition"]
        .value_counts()
        .rename_axis("Attrition")
        .reset_index(name="Frequency")
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True
        )

    with col2:
        st.bar_chart(
            distribution.set_index("Attrition")
        )

    st.divider()

    # ======================================
    # 8. PREVIEW DATASET
    # ======================================

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.success("Dataset berhasil dimuat.")

else:
    st.error(
        "Dataset tidak ditemukan. "
        "Pastikan file CSV berada di dalam folder data."
    )
