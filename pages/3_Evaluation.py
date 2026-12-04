
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Evaluation | Employee Attrition",
    page_icon="📊",
    layout="wide"
)

st.title("Model Evaluation")
st.write(
    "Halaman ini menyajikan hasil evaluasi dan perbandingan "
    "algoritma Machine Learning untuk prediksi employee attrition."
)

st.divider()


# =====================================================
# 2. HASIL CROSS-VALIDATION
# =====================================================

st.subheader("Perbandingan Hasil Cross-Validation")

cv_data = {
    "Model": [
        "Logistic Regression",
        "Linear SVM",
        "SVM RBF",
        "Random Forest",
        "Extra Trees",
        "Decision Tree",
        "Dummy Classifier"
    ],
    "Accuracy": [
        0.7534, 0.7500, 0.8461, 0.8614,
        0.8563, 0.7789, 0.8384
    ],
    "Precision": [
        0.3721, 0.3638, 0.5203, 0.8762,
        0.7394, 0.3037, 0.0000
    ],
    "Recall": [
        0.7368, 0.7211, 0.6316, 0.1737,
        0.1789, 0.2684, 0.0000
    ],
    "F1-score": [
        0.4925, 0.4822, 0.5680, 0.2835,
        0.2806, 0.2801, 0.0000
    ],
    "ROC-AUC": [
        0.8273, 0.8237, 0.8188, 0.8043,
        0.8007, 0.5728, 0.5000
    ],
    "Average Precision": [
        0.6058, 0.5998, 0.5902, 0.5502,
        0.5331, 0.1995, 0.1616
    ]
}

cv_df = pd.DataFrame(cv_data)

st.dataframe(
    cv_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-score": "{:.4f}",
        "ROC-AUC": "{:.4f}",
        "Average Precision": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Nilai merupakan rata-rata hasil stratified 5-fold "
    "cross-validation sebelum hyperparameter tuning."
)


# =====================================================
# 3. VISUALISASI CROSS-VALIDATION
# =====================================================

st.subheader("Visualisasi Perbandingan Model")

metric_choice = st.selectbox(
    "Pilih metrik evaluasi",
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Average Precision"
    ]
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    cv_df["Model"],
    cv_df[metric_choice]
)

ax.set_title(
    f"Perbandingan Model berdasarkan {metric_choice}"
)
ax.set_ylabel(metric_choice)
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=35)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =====================================================
# 4. HASIL TESTING SET
# =====================================================

st.divider()

st.subheader("Evaluasi pada Testing Set")

test_data = {
    "Model": [
        "SVM RBF",
        "Logistic Regression",
        "Extra Trees",
        "Random Forest"
    ],
    "Accuracy": [
        0.7857, 0.7687, 0.8435, 0.8401
    ],
    "Precision": [
        0.3947, 0.3765, 0.5102, 0.5000
    ],
    "Recall": [
        0.6383, 0.6809, 0.5319, 0.1277
    ],
    "F1-score": [
        0.4878, 0.4848, 0.5208, 0.2034
    ],
    "ROC-AUC": [
        0.8231, 0.8120, 0.8112, 0.7914
    ],
    "Average Precision": [
        0.5967, 0.5879, 0.5676, 0.4413
    ]
}

test_df = pd.DataFrame(test_data)

st.dataframe(
    test_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-score": "{:.4f}",
        "ROC-AUC": "{:.4f}",
        "Average Precision": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Hasil pengujian pada testing set menggunakan "
    "threshold standar sebesar 0,50."
)


# =====================================================
# 5. THRESHOLD OPTIMIZATION
# =====================================================

st.divider()

st.subheader("Evaluasi Threshold Optimization")

st.markdown("""
Threshold menentukan batas probabilitas untuk mengklasifikasikan
karyawan sebagai berpotensi mengalami attrition.

Dalam penelitian ini, threshold alternatif dipilih melalui
maksimalisasi F2-score menggunakan prediksi out-of-fold (OOF)
pada data training dengan stratified 5-fold cross-validation.

F2-score memberikan bobot lebih besar pada Recall dibandingkan
Precision. Testing set tidak digunakan untuk memilih threshold.
""")

threshold_data = {
    "Model": [
        "SVM RBF",
        "Logistic Regression",
        "Random Forest",
        "Extra Trees"
    ],
    "Threshold": [0.16, 0.57, 0.18, 0.35],
    "Accuracy": [0.7789, 0.8231, 0.7245, 0.7619],
    "Precision": [0.3953, 0.4627, 0.3482, 0.3708],
    "Recall": [0.7234, 0.6596, 0.8298, 0.7021],
    "F1-score": [0.5113, 0.5439, 0.4906, 0.4853],
    "F2-score": [0.6204, 0.6078, 0.6500, 0.5957]
}

threshold_df = pd.DataFrame(threshold_data)

st.dataframe(
    threshold_df.style.format({
        "Threshold": "{:.2f}",
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-score": "{:.4f}",
        "F2-score": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Seluruh metrik pada tabel ini merupakan hasil evaluasi "
    "testing set menggunakan threshold terpilih dari data training."
)


# =====================================================
# 6. CONFUSION MATRIX
# =====================================================

st.divider()

st.subheader("Confusion Matrix pada Threshold Terpilih")

st.caption(
    "Confusion matrix dihitung pada testing set menggunakan "
    "threshold hasil optimasi pada data training."
)

confusion_data = {
    "Model": [
        "SVM RBF",
        "Logistic Regression",
        "Random Forest",
        "Extra Trees"
    ],
    "TN": [195, 211, 174, 191],
    "FP": [52, 36, 73, 56],
    "FN": [13, 16, 8, 14],
    "TP": [34, 31, 39, 33]
}

confusion_df = pd.DataFrame(confusion_data)

selected_model = st.selectbox(
    "Pilih model untuk melihat confusion matrix",
    confusion_df["Model"]
)

selected = confusion_df[
    confusion_df["Model"] == selected_model
].iloc[0]

cm = [
    [int(selected["TN"]), int(selected["FP"])],
    [int(selected["FN"]), int(selected["TP"])]
]

fig, ax = plt.subplots(figsize=(5, 4))

image = ax.imshow(cm)

ax.set_title(
    f"Confusion Matrix - {selected_model}"
)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_xticklabels(["No", "Yes"])

ax.set_yticks([0, 1])
ax.set_yticklabels(["No", "Yes"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            cm[i][j],
            ha="center",
            va="center",
            color="black",
            fontsize=12
        )

fig.colorbar(image, ax=ax)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.markdown("""
**Keterangan:**

- **TN (True Negative):** karyawan tidak mengalami attrition dan diprediksi tidak attrition.
- **FP (False Positive):** karyawan tidak mengalami attrition tetapi diprediksi attrition.
- **FN (False Negative):** karyawan mengalami attrition tetapi diprediksi tidak attrition.
- **TP (True Positive):** karyawan mengalami attrition dan diprediksi attrition.
""")


# =====================================================
# 7. INTERPRETASI HASIL
# =====================================================

st.divider()

st.subheader("Interpretasi Hasil Evaluasi")

st.markdown("""
Berdasarkan hasil evaluasi, SVM RBF menunjukkan kemampuan
diskriminasi terbaik di antara empat model yang diuji pada
testing set menggunakan threshold standar 0,50.

SVM RBF memperoleh ROC-AUC sebesar 0,8231 dan Average
Precision sebesar 0,5967. Kedua nilai tersebut merupakan
yang tertinggi di antara empat model pada pengujian tersebut.

Setelah optimasi threshold, Random Forest dengan threshold
0,18 menghasilkan Recall sebesar 0,8298 dan F2-score sebesar
0,6500. Hasil ini menunjukkan kemampuan lebih tinggi dalam
mendeteksi kasus attrition dibandingkan model lainnya pada
threshold terpilih.

Namun, peningkatan Recall Random Forest disertai penurunan
Precision menjadi 0,3482. Artinya, model dapat mendeteksi
lebih banyak kasus attrition, tetapi juga menghasilkan
lebih banyak false positive.

Dengan demikian, pemilihan model perlu mempertimbangkan
tujuan penggunaan. SVM RBF lebih unggul berdasarkan
ROC-AUC dan Average Precision pada threshold standar,
sedangkan Random Forest lebih sesuai ketika prioritas
utama adalah mendeteksi sebanyak mungkin kasus attrition.
""")

st.info(
    "Accuracy tidak dapat dijadikan satu-satunya ukuran "
    "performa karena distribusi kelas Attrition tidak seimbang."
)


# =====================================================
# 8. RINGKASAN EVALUASI
# =====================================================

st.divider()

st.subheader("Ringkasan Evaluasi")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "ROC-AUC Tertinggi",
        "0.8231",
        help="SVM RBF pada threshold standar."
    )
    st.caption("SVM RBF")

with col2:
    st.metric(
        "Recall Tertinggi",
        "82.98%",
        help="Random Forest setelah optimasi threshold."
    )
    st.caption("Random Forest")

with col3:
    st.metric(
        "F2-score Tertinggi",
        "0.6500",
        help="Random Forest setelah optimasi threshold."
    )
    st.caption("Random Forest")
