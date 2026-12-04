
from pathlib import Path
import joblib
import pandas as pd
import sklearn

# Lokasi file
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "attrition_models.joblib"
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

# Memuat model
artifacts = joblib.load(MODEL_PATH)

print("Scikit-learn:", sklearn.__version__)
print("\nModel berhasil dimuat!")

# Mengambil nama fitur dari model
feature_names = artifacts["feature_names"]

print("Jumlah fitur:", len(feature_names))

# Membaca dataset
df = pd.read_csv(DATA_PATH)

# Mengambil satu baris data sebagai contoh input
sample_data = df[feature_names].iloc[[0]].copy()

print("\nContoh input:")
print(sample_data)

# Menguji prediksi masing-masing model
for model_name, info in artifacts["models"].items():

    model = info["model"]
    threshold = info["threshold"]

    # Menghitung probabilitas kelas positif (Attrition = Yes)
    probability = model.predict_proba(sample_data)[0, 1]

    # Menentukan hasil berdasarkan threshold
    prediction = "Yes" if probability >= threshold else "No"

    print(f"\nModel: {model_name}")
    print(f"Threshold: {threshold}")
    print(f"Probabilitas Attrition: {probability:.4f}")
    print(f"Prediksi Attrition: {prediction}")

print("\nDAFTAR 30 FITUR MODEL")
print("=" * 50)

for i, feature in enumerate(feature_names, start=1):
    print(f"{i:2}. {feature} | Tipe: {df[feature].dtype}")