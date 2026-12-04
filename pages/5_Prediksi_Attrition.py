
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Prediksi Attrition",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "attrition_models.joblib"
)


# =====================================================
# 2. MEMUAT DATASET DAN MODEL
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
    artifacts = load_models()

except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e}")
    st.stop()

except Exception as e:
    st.error(f"Gagal memuat dataset atau model: {e}")
    st.stop()


# Memeriksa struktur file deployment
if not isinstance(artifacts, dict):
    st.error("Format file deployment tidak sesuai.")
    st.stop()

if "feature_names" not in artifacts or "models" not in artifacts:
    st.error(
        "Informasi fitur atau model tidak ditemukan "
        "dalam file deployment."
    )
    st.stop()


feature_names = list(artifacts["feature_names"])
models = artifacts["models"]


if len(feature_names) == 0 or not isinstance(models, dict) or len(models) == 0:
    st.error(
        "Informasi fitur atau model tidak ditemukan "
        "dalam file deployment."
    )
    st.stop()


# Memastikan seluruh fitur tersedia di dataset
missing_dataset_features = [
    feature
    for feature in feature_names
    if feature not in df.columns
]

if missing_dataset_features:
    st.error(
        "Beberapa fitur model tidak ditemukan dalam dataset: "
        + ", ".join(missing_dataset_features)
    )
    st.stop()


# =====================================================
# 3. LABEL DAN PENJELASAN VARIABEL
# =====================================================

display_labels = {
    "Age": "Usia karyawan",
    "BusinessTravel": "Frekuensi perjalanan dinas",
    "DailyRate": "Tarif harian",
    "Department": "Departemen",
    "DistanceFromHome": "Jarak rumah ke tempat kerja",
    "Education": "Jenjang pendidikan",
    "EducationField": "Bidang pendidikan",
    "EnvironmentSatisfaction": "Kepuasan terhadap lingkungan kerja",
    "Gender": "Jenis kelamin",
    "HourlyRate": "Tarif per jam",
    "JobInvolvement": "Keterlibatan dalam pekerjaan",
    "JobLevel": "Level jabatan",
    "JobRole": "Posisi atau jabatan pekerjaan",
    "JobSatisfaction": "Kepuasan terhadap pekerjaan",
    "MaritalStatus": "Status pernikahan",
    "MonthlyIncome": "Pendapatan bulanan",
    "MonthlyRate": "Tarif bulanan",
    "NumCompaniesWorked": "Jumlah perusahaan tempat pernah bekerja",
    "OverTime": "Pelaksanaan lembur",
    "PercentSalaryHike": "Persentase kenaikan gaji",
    "PerformanceRating": "Penilaian kinerja",
    "RelationshipSatisfaction": "Kepuasan terhadap hubungan kerja",
    "StockOptionLevel": "Tingkat fasilitas opsi saham",
    "TotalWorkingYears": "Total pengalaman kerja sepanjang karier",
    "TrainingTimesLastYear": "Jumlah pelatihan selama tahun lalu",
    "WorkLifeBalance": "Keseimbangan kehidupan dan pekerjaan",
    "YearsAtCompany": "Lama bekerja di perusahaan ini",
    "YearsInCurrentRole": "Lama menjalankan jabatan saat ini",
    "YearsSinceLastPromotion": "Lama sejak promosi jabatan terakhir",
    "YearsWithCurrManager": "Lama bekerja dengan atasan saat ini",
}


help_text = {
    "Age": "Masukkan usia karyawan dalam tahun.",
    "BusinessTravel": "Seberapa sering karyawan melakukan perjalanan dinas.",
    "DailyRate": "Nilai tarif harian sebagaimana tercatat dalam dataset.",
    "Department": "Unit atau departemen tempat karyawan bekerja.",
    "DistanceFromHome": "Jarak rumah ke tempat kerja sesuai satuan dalam dataset.",
    "Education": "Jenjang pendidikan terakhir karyawan.",
    "EducationField": "Bidang pendidikan atau keahlian akademik karyawan.",
    "EnvironmentSatisfaction": "Penilaian karyawan terhadap lingkungan kerjanya.",
    "Gender": "Jenis kelamin sebagaimana tercatat dalam data.",
    "HourlyRate": "Nilai tarif per jam sebagaimana tercatat dalam dataset.",
    "JobInvolvement": "Tingkat keterlibatan karyawan dalam pelaksanaan pekerjaan.",
    "JobLevel": "Tingkatan jabatan karyawan dalam struktur perusahaan.",
    "JobRole": "Posisi atau fungsi pekerjaan karyawan.",
    "JobSatisfaction": "Penilaian karyawan terhadap kepuasan pekerjaannya.",
    "MaritalStatus": "Status pernikahan karyawan.",
    "MonthlyIncome": "Jumlah pendapatan karyawan setiap bulan.",
    "MonthlyRate": "Nilai tarif bulanan sebagaimana tercatat dalam dataset.",
    "NumCompaniesWorked": "Jumlah perusahaan tempat karyawan pernah bekerja.",
    "OverTime": "Apakah karyawan melakukan pekerjaan di luar jam kerja normal?",
    "PercentSalaryHike": "Persentase peningkatan gaji yang diterima karyawan.",
    "PerformanceRating": "Kategori hasil penilaian kinerja karyawan.",
    "RelationshipSatisfaction": "Penilaian terhadap hubungan karyawan dengan orang lain di lingkungan kerja.",
    "StockOptionLevel": "Tingkatan fasilitas opsi saham yang tercatat untuk karyawan.",
    "TotalWorkingYears": "Akumulasi pengalaman kerja dari seluruh perusahaan, bukan hanya perusahaan saat ini.",
    "TrainingTimesLastYear": "Berapa kali karyawan mengikuti pelatihan selama tahun sebelumnya.",
    "WorkLifeBalance": "Penilaian keseimbangan antara pekerjaan dan kehidupan pribadi.",
    "YearsAtCompany": "Masa kerja karyawan di perusahaan saat ini.",
    "YearsInCurrentRole": "Lama karyawan menduduki posisi atau jabatan yang sekarang.",
    "YearsSinceLastPromotion": "Jarak waktu sejak karyawan terakhir kali mendapatkan promosi.",
    "YearsWithCurrManager": "Lama karyawan bekerja di bawah atasan langsung yang sekarang.",
}


# =====================================================
# 4. TERJEMAHAN KATEGORI TEKS
# =====================================================

category_labels = {
    "BusinessTravel": {
        "Non-Travel": "Tidak melakukan perjalanan dinas",
        "Travel_Rarely": "Jarang melakukan perjalanan dinas",
        "Travel_Frequently": "Sering melakukan perjalanan dinas",
    },
    "Department": {
        "Human Resources": "Sumber Daya Manusia",
        "Research & Development": "Penelitian dan Pengembangan",
        "Sales": "Penjualan",
    },
    "EducationField": {
        "Human Resources": "Sumber Daya Manusia",
        "Life Sciences": "Ilmu Hayati",
        "Marketing": "Pemasaran",
        "Medical": "Kesehatan atau Kedokteran",
        "Other": "Lainnya",
        "Technical Degree": "Pendidikan Teknik",
    },
    "Gender": {
        "Male": "Laki-laki",
        "Female": "Perempuan",
    },
    "JobRole": {
        "Healthcare Representative": "Perwakilan Layanan Kesehatan",
        "Human Resources": "Sumber Daya Manusia",
        "Laboratory Technician": "Teknisi Laboratorium",
        "Manager": "Manajer",
        "Manufacturing Director": "Direktur Manufaktur",
        "Research Director": "Direktur Penelitian",
        "Research Scientist": "Peneliti",
        "Sales Executive": "Eksekutif Penjualan",
        "Sales Representative": "Perwakilan Penjualan",
    },
    "MaritalStatus": {
        "Divorced": "Bercerai",
        "Married": "Menikah",
        "Single": "Belum menikah",
    },
    "OverTime": {
        "Yes": "Ya",
        "No": "Tidak",
    },
}


# =====================================================
# 5. TERJEMAHAN KATEGORI BERKODE ANGKA
# =====================================================

coded_options = {
    "Education": {
        1: "Di bawah perguruan tinggi",
        2: "Pendidikan perguruan tinggi",
        3: "Sarjana",
        4: "Magister",
        5: "Doktor",
    },
    "EnvironmentSatisfaction": {
        1: "Rendah",
        2: "Sedang",
        3: "Tinggi",
        4: "Sangat tinggi",
    },
    "JobInvolvement": {
        1: "Rendah",
        2: "Sedang",
        3: "Tinggi",
        4: "Sangat tinggi",
    },
    "JobSatisfaction": {
        1: "Rendah",
        2: "Sedang",
        3: "Tinggi",
        4: "Sangat tinggi",
    },
    "JobLevel": {
        1: "Level 1",
        2: "Level 2",
        3: "Level 3",
        4: "Level 4",
        5: "Level 5",
    },
    "PerformanceRating": {
        1: "Rendah",
        2: "Baik",
        3: "Sangat baik",
        4: "Istimewa",
    },
    "RelationshipSatisfaction": {
        1: "Rendah",
        2: "Sedang",
        3: "Tinggi",
        4: "Sangat tinggi",
    },
    "StockOptionLevel": {
        0: "Tidak memiliki opsi saham",
        1: "Level 1",
        2: "Level 2",
        3: "Level 3",
    },
    "WorkLifeBalance": {
        1: "Buruk",
        2: "Cukup baik",
        3: "Baik",
        4: "Sangat baik",
    },
}


# =====================================================
# 6. PENGELOMPOKAN 30 VARIABEL
# =====================================================

feature_groups = {
    "A. Profil Karyawan": [
        "Age",
        "Gender",
        "MaritalStatus",
        "Education",
        "EducationField",
    ],
    "B. Riwayat dan Kondisi Pekerjaan": [
        "BusinessTravel",
        "Department",
        "JobRole",
        "JobLevel",
        "NumCompaniesWorked",
        "TotalWorkingYears",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsWithCurrManager",
        "YearsSinceLastPromotion",
        "DistanceFromHome",
    ],
    "C. Kepuasan dan Lingkungan Kerja": [
        "EnvironmentSatisfaction",
        "JobInvolvement",
        "JobSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
        "OverTime",
        "TrainingTimesLastYear",
    ],
    "D. Kompensasi dan Kinerja": [
        "DailyRate",
        "HourlyRate",
        "MonthlyIncome",
        "MonthlyRate",
        "PercentSalaryHike",
        "PerformanceRating",
        "StockOptionLevel",
    ],
}


# Memastikan seluruh fitur tercakup tepat satu kali
grouped_features = [
    feature
    for features in feature_groups.values()
    for feature in features
]

if (
    len(grouped_features) != len(feature_names)
    or set(grouped_features) != set(feature_names)
):
    st.error(
        "Pengelompokan variabel tidak sesuai dengan "
        "fitur yang digunakan model."
    )
    st.stop()


# Memastikan fitur yang digunakan memiliki label dan penjelasan
missing_labels = [
    feature for feature in feature_names
    if feature not in display_labels or feature not in help_text
]

if missing_labels:
    st.error(
        "Label atau penjelasan belum tersedia untuk fitur: "
        + ", ".join(missing_labels)
    )
    st.stop()


# =====================================================
# 7. FUNGSI VALIDASI INPUT
# =====================================================

def validate_employee_input(data, reference_data, expected_features):

    errors = []

    # A. Pemeriksaan struktur input
    if len(data) != 1:
        errors.append(
            "Input harus berisi tepat satu profil karyawan."
        )
        return errors

    if data.columns.duplicated().any():
        errors.append(
            "Terdapat nama variabel yang duplikat."
        )

    if list(data.columns) != list(expected_features):
        errors.append(
            "Urutan atau nama fitur tidak sesuai dengan model."
        )
        return errors

    if data.isnull().any().any():
        errors.append(
            "Seluruh variabel harus memiliki nilai."
        )
        return errors

    row = data.iloc[0]

    # B. Pemeriksaan nilai numerik dan kategorikal
    for column in expected_features:

        if column not in reference_data.columns:
            errors.append(
                f"Variabel {column} tidak ditemukan dalam dataset."
            )
            continue

        if pd.api.types.is_numeric_dtype(reference_data[column]):

            value = row[column]

            if not isinstance(
                value,
                (int, float, np.integer, np.floating)
            ):
                errors.append(
                    f"{column} harus berupa angka."
                )
                continue

            if not np.isfinite(value):
                errors.append(
                    f"{column} harus berupa angka yang valid."
                )
                continue

            minimum = reference_data[column].min()
            maximum = reference_data[column].max()

            if value < minimum or value > maximum:
                errors.append(
                    f"{column} harus berada pada rentang "
                    f"{minimum} sampai {maximum}."
                )

            if value != int(value):
                errors.append(
                    f"{column} harus berupa bilangan bulat."
                )

        else:

            allowed_values = (
                reference_data[column]
                .dropna()
                .unique()
                .tolist()
            )

            if row[column] not in allowed_values:
                errors.append(
                    f"Kategori {column} tidak dikenali."
                )

    # C. Pemeriksaan hubungan antarvariabel
    if not errors:

        if row["YearsAtCompany"] > row["TotalWorkingYears"]:
            errors.append(
                "Lama bekerja di perusahaan tidak boleh "
                "melebihi total pengalaman kerja."
            )

        if row["YearsInCurrentRole"] > row["YearsAtCompany"]:
            errors.append(
                "Lama bekerja pada jabatan saat ini tidak boleh "
                "melebihi masa kerja di perusahaan."
            )

        if row["YearsWithCurrManager"] > row["YearsAtCompany"]:
            errors.append(
                "Lama bekerja dengan atasan saat ini tidak boleh "
                "melebihi masa kerja di perusahaan."
            )

        if row["YearsSinceLastPromotion"] > row["YearsAtCompany"]:
            errors.append(
                "Lama sejak promosi terakhir tidak boleh "
                "melebihi masa kerja di perusahaan."
            )

    return errors


# =====================================================
# 8. FUNGSI MENENTUKAN KELAS POSITIF
# =====================================================

def get_positive_class_index(model):

    if not hasattr(model, "classes_"):
        raise AttributeError(
            "Model tidak memiliki informasi kelas."
        )

    classes = list(model.classes_)

    # Mendukung target yang dikodekan sebagai 1
    if 1 in classes:
        return classes.index(1)

    # Mendukung target yang menggunakan label Yes
    if "Yes" in classes:
        return classes.index("Yes")

    raise ValueError(
        "Kelas positif Attrition Yes tidak ditemukan "
        "pada model."
    )


# =====================================================
# 9. JUDUL DAN PENJELASAN
# =====================================================

st.title("Prediksi Employee Attrition")

st.write(
    """
    Halaman ini digunakan untuk memperkirakan kemungkinan
    karyawan meninggalkan perusahaan (employee attrition)
    berdasarkan karakteristik personal, kondisi pekerjaan,
    kepuasan kerja, serta kompensasi dan kinerja.

    Prediksi dilakukan menggunakan model Machine Learning
    yang telah dilatih, yaitu Support Vector Machine (SVM RBF)
    dan Random Forest.
    """
)

st.info(
    "Lengkapi informasi karyawan pada formulir berikut. "
    "Gunakan informasi yang paling sesuai dengan kondisi "
    "karyawan yang ingin dianalisis."
)


# =====================================================
# 10. FORMULIR INPUT KARYAWAN
# =====================================================

st.subheader("Formulir Profil Karyawan")

st.write(
    "Lengkapi informasi berikut berdasarkan kondisi "
    "karyawan yang ingin dianalisis."
)

input_values = {}

with st.form(key="employee_attrition_input_form"):

    for group_name, features in feature_groups.items():

        st.markdown(f"### {group_name}")

        columns = st.columns(2)

        for i, feature in enumerate(features):

            with columns[i % 2]:

                label = display_labels[feature]
                description = help_text[feature]

                # A. Variabel kategorikal berkode angka
                if feature in coded_options:

                    available_values = sorted(
                        df[feature]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    options = [
                        value
                        for value in coded_options[feature]
                        if value in available_values
                    ]

                    if not options:
                        st.error(
                            f"Tidak ada pilihan kategori yang tersedia "
                            f"untuk {feature}."
                        )
                        st.stop()

                    default_value = int(
                        df[feature].mode().iloc[0]
                    )

                    input_values[feature] = st.selectbox(
                        label,
                        options=options,
                        index=options.index(default_value),
                        format_func=lambda x, mapping=coded_options[feature]:
                            f"{x} - {mapping[x]}",
                        help=description,
                        key=f"employee_{feature}"
                    )

                # B. Variabel kategorikal berbentuk teks
                elif not pd.api.types.is_numeric_dtype(df[feature]):

                    options = sorted(
                        df[feature]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    if not options:
                        st.error(
                            f"Tidak ada pilihan kategori yang tersedia "
                            f"untuk {feature}."
                        )
                        st.stop()

                    default_value = df[feature].mode().iloc[0]
                    labels = category_labels.get(feature, {})

                    input_values[feature] = st.selectbox(
                        label,
                        options=options,
                        index=options.index(default_value),
                        format_func=lambda x, mapping=labels:
                            mapping.get(x, x),
                        help=description,
                        key=f"employee_{feature}"
                    )

                # C. Variabel numerik biasa
                else:

                    minimum = int(df[feature].min())
                    maximum = int(df[feature].max())
                    default = int(df[feature].median())

                    input_values[feature] = st.number_input(
                        label,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=1,
                        help=description,
                        key=f"employee_{feature}"
                    )

        st.divider()

    submitted = st.form_submit_button(
        "Prediksi Attrition",
        type="primary",
        use_container_width=True
    )


# =====================================================
# 11. PROSES VALIDASI DAN PREDIKSI
# =====================================================

if submitted:

    # Menyusun input sesuai urutan fitur model
    input_df = pd.DataFrame(
        [[input_values[feature] for feature in feature_names]],
        columns=feature_names
    )

    st.subheader("Hasil Prediksi")

    # A. Validasi input
    validation_errors = validate_employee_input(
        input_df,
        df,
        feature_names
    )

    if validation_errors:

        st.error(
            "Input tidak valid. Silakan periksa kembali."
        )

        for error in validation_errors:
            st.warning(error)

    else:

        # B. Proses prediksi seluruh model
        results = []

        try:

            for model_name, info in models.items():

                if not isinstance(info, dict):
                    raise ValueError(
                        f"Format informasi model {model_name} tidak sesuai."
                    )

                if "model" not in info or "threshold" not in info:
                    raise ValueError(
                        f"Informasi model atau threshold "
                        f"{model_name} tidak lengkap."
                    )

                model = info["model"]
                threshold = float(info["threshold"])

                if not 0 <= threshold <= 1:
                    raise ValueError(
                        f"Threshold model {model_name} "
                        "harus berada pada rentang 0 sampai 1."
                    )

                if not hasattr(model, "predict_proba"):
                    raise AttributeError(
                        f"Model {model_name} tidak mendukung "
                        "predict_proba."
                    )

                positive_index = get_positive_class_index(model)

                probabilities = model.predict_proba(input_df)

                if probabilities.ndim != 2:
                    raise ValueError(
                        f"Format probabilitas model {model_name} "
                        "tidak sesuai."
                    )

                probability = float(
                    probabilities[0, positive_index]
                )

                if not np.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError(
                        f"Probabilitas yang dihasilkan model "
                        f"{model_name} tidak valid."
                    )

                prediction = (
                    "Yes"
                    if probability >= threshold
                    else "No"
                )

                results.append({
                    "model": model_name,
                    "probability": probability,
                    "threshold": threshold,
                    "prediction": prediction
                })

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat proses prediksi: {e}"
            )
            st.stop()

        # C. Menampilkan hasil prediksi
        st.success(
            "Validasi berhasil. Prediksi seluruh model selesai."
        )

        st.write(
            "Berikut hasil analisis dari model Machine Learning:"
        )

        result_columns = st.columns(min(len(results), 2))

        for i, result in enumerate(results):

            with result_columns[i % len(result_columns)]:

                st.markdown(f"### {result['model']}")

                st.metric(
                    label="Probabilitas Attrition",
                    value=f"{result['probability']:.2%}"
                )

                st.write(
                    f"Threshold: **{result['threshold']:.2%}**"
                )

                if result["prediction"] == "Yes":
                    st.error("Prediksi: Attrition Yes")
                else:
                    st.success("Prediksi: Attrition No")

        # D. Tabel perbandingan hasil
        st.subheader("Perbandingan Hasil Model")

        result_df = pd.DataFrame(results)

        result_df["probability"] = result_df[
            "probability"
        ].map(lambda x: f"{x:.2%}")

        result_df["threshold"] = result_df[
            "threshold"
        ].map(lambda x: f"{x:.2%}")

        result_df = result_df.rename(columns={
            "model": "Model",
            "probability": "Probabilitas Attrition",
            "threshold": "Threshold",
            "prediction": "Hasil Prediksi"
        })

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )

        # E. Catatan interpretasi
        st.info(
            """
            **Catatan interpretasi:**

            Probabilitas merupakan estimasi yang dihasilkan oleh model,
            bukan kepastian bahwa karyawan akan meninggalkan perusahaan.

            Hasil klasifikasi ditentukan berdasarkan threshold masing-masing
            model. Oleh karena itu, hasil prediksi antar-model dapat berbeda.

            Prediksi ini merupakan alat bantu analisis dan tidak sebaiknya
            menjadi satu-satunya dasar pengambilan keputusan kepegawaian.
            """
        )
