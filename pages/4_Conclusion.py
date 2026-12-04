
import streamlit as st

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Conclusion | Employee Attrition",
    page_icon="📌",
    layout="wide"
)

st.title("Conclusion")
st.write(
    "Halaman ini menyajikan kesimpulan penelitian "
    "prediksi employee attrition menggunakan Machine Learning."
)

st.divider()


# =====================================================
# 2. RINGKASAN PENELITIAN
# =====================================================

st.subheader("Research Overview")

st.markdown("""
Penelitian ini bertujuan mengembangkan model Machine Learning
untuk memprediksi employee attrition berdasarkan karakteristik
demografis, riwayat pekerjaan, kepuasan kerja, dan kondisi
lingkungan kerja karyawan.

Dataset yang digunakan adalah IBM HR Analytics Employee
Attrition & Performance yang terdiri dari 1.470 observasi
dan 35 variabel.

Tahapan penelitian meliputi eksplorasi data, preprocessing,
perbandingan algoritma klasifikasi, hyperparameter tuning,
evaluasi model, optimasi threshold, serta implementasi model
terpilih ke dalam aplikasi berbasis Streamlit.
""")


# =====================================================
# 3. TEMUAN UTAMA
# =====================================================

st.subheader("Key Findings")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Jumlah Karyawan",
        "1.470"
    )

with col2:
    st.metric(
        "Attrition Rate",
        "16,12%"
    )

with col3:
    st.metric(
        "Jumlah Algoritma",
        "7"
    )

st.markdown("""
Temuan utama penelitian:

1. Dataset memiliki distribusi kelas yang tidak seimbang,
   dengan 237 karyawan mengalami attrition (16,12%) dan
   1.233 karyawan tidak mengalami attrition (83,88%).

2. Tujuh algoritma klasifikasi menunjukkan karakteristik
   performa yang berbeda berdasarkan Accuracy, Precision,
   Recall, F1-score, ROC-AUC, dan Average Precision.

3. SVM RBF menunjukkan kemampuan diskriminasi terbaik
   berdasarkan ROC-AUC dan Average Precision pada testing
   set dengan threshold standar.

4. Random Forest menghasilkan peningkatan kemampuan
   mendeteksi kasus attrition setelah threshold dioptimalkan.

5. Evaluasi model perlu mempertimbangkan ketidakseimbangan
   kelas dan konsekuensi kesalahan klasifikasi.
""")


# =====================================================
# 4. HASIL PERBANDINGAN MODEL
# =====================================================

st.divider()

st.subheader("Model Performance Summary")

st.markdown("""
Hasil evaluasi pada testing set menunjukkan perbedaan
performa antara model menggunakan threshold standar
dan threshold hasil optimasi.
""")

st.markdown("**SVM RBF — Threshold 0,50**")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("ROC-AUC", "0.8231")

with col2:
    st.metric("Average Precision", "0.5967")

with col3:
    st.metric("Recall", "63.83%")

st.markdown("""
SVM RBF memiliki ROC-AUC dan Average Precision tertinggi
di antara empat model yang dibandingkan pada testing set
menggunakan threshold standar. Model ini dipilih untuk
mengidentifikasi pola dan memberikan pemeringkatan
probabilitas attrition.
""")

st.divider()

st.markdown("**Random Forest — Threshold 0,18**")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Recall", "82.98%")

with col2:
    st.metric("F2-score", "0.6500")

with col3:
    st.metric("Precision", "34.82%")

st.markdown("""
Random Forest menunjukkan kemampuan deteksi kasus attrition
tertinggi setelah optimasi threshold. Namun, peningkatan
Recall disertai penurunan Precision sehingga lebih banyak
karyawan yang diprediksi attrition ternyata tidak mengalami
attrition.
""")

st.info(
    "Threshold alternatif dipilih melalui maksimalisasi "
    "F2-score menggunakan prediksi out-of-fold pada data "
    "training, bukan berdasarkan optimasi pada testing set."
)


# =====================================================
# 5. INTERPRETASI FITUR
# =====================================================

st.divider()

st.subheader("Feature Interpretation")

st.markdown("""
Berdasarkan permutation importance pada model SVM RBF,
variabel OverTime merupakan fitur dengan kontribusi terbesar
terhadap performa prediksi model.

Variabel tersebut diikuti oleh JobSatisfaction,
NumCompaniesWorked, EnvironmentSatisfaction, dan
YearsSinceLastPromotion.

Analisis tambahan menunjukkan bahwa tingkat attrition
pada karyawan yang bekerja lembur (OverTime = Yes) sebesar
30,53%, sedangkan pada karyawan yang tidak bekerja lembur
(OverTime = No) sebesar 10,44%.

Temuan ini menunjukkan bahwa OverTime memiliki kontribusi
penting dalam pola prediksi attrition pada dataset yang
digunakan.
""")

st.caption(
    "Permutation importance menunjukkan kontribusi fitur "
    "terhadap performa prediksi model, bukan hubungan sebab-akibat."
)


# =====================================================
# 6. KETERBATASAN PENELITIAN
# =====================================================

st.divider()

st.subheader("Research Limitations")

st.markdown("""
Penelitian ini memiliki beberapa keterbatasan:

1. Dataset IBM HR Analytics merupakan dataset benchmark
   sintetis sehingga belum tentu merepresentasikan kondisi
   nyata organisasi tertentu.

2. Distribusi kelas target tidak seimbang. Oleh karena itu,
   Accuracy saja tidak cukup untuk menggambarkan performa
   model secara menyeluruh.

3. Model mempelajari pola berdasarkan data historis dan
   tidak dapat membuktikan hubungan sebab-akibat antara
   karakteristik karyawan dan keputusan untuk keluar.

4. Performa model dapat berubah apabila diterapkan pada
   organisasi, populasi, atau periode waktu yang berbeda.

5. Hasil prediksi merupakan estimasi probabilistik dan
   bukan kepastian bahwa seorang karyawan akan keluar.

6. Hasil clustering pada penelitian bersifat eksploratif
   karena nilai Silhouette Score relatif rendah.
""")


# =====================================================
# 7. REKOMENDASI PENGEMBANGAN
# =====================================================

st.divider()

st.subheader("Future Development")

st.markdown("""
Pengembangan selanjutnya dapat dilakukan melalui:

1. Pengujian model menggunakan data organisasi nyata
   dengan memperhatikan privasi dan keamanan data.

2. Evaluasi model secara berkala untuk mendeteksi perubahan
   distribusi data atau model drift.

3. Pengembangan Explainable AI untuk membantu memahami
   kontribusi fitur terhadap hasil prediksi.

4. Pengujian model pada populasi dan periode waktu berbeda
   untuk mengetahui kemampuan generalisasi.

5. Pengembangan mekanisme monitoring dan pembaruan model
   secara terkontrol.
""")


# =====================================================
# 8. PENUTUP
# =====================================================

st.divider()

st.subheader("Final Conclusion")

st.markdown("""
Penelitian berhasil mengembangkan dan membandingkan tujuh
algoritma Machine Learning untuk prediksi employee attrition.
Berdasarkan hasil pengujian, SVM RBF memberikan kemampuan
diskriminasi terbaik pada threshold standar, sedangkan
Random Forest dengan threshold 0,18 memberikan kemampuan
deteksi kasus attrition yang lebih tinggi.

Kedua model kemudian diintegrasikan ke dalam aplikasi
Streamlit agar dapat digunakan untuk menghasilkan estimasi
probabilitas attrition berdasarkan karakteristik karyawan.
""")

st.success(
    "Aplikasi prediksi employee attrition telah dikembangkan "
    "sebagai implementasi hasil penelitian Machine Learning."
)

st.caption(
    "Hasil prediksi merupakan alat bantu analisis dan tidak "
    "boleh dijadikan satu-satunya dasar pengambilan keputusan "
    "terkait karyawan."
)
