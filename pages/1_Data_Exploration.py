
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="Data Exploration",
    page_icon="📊",
    layout="wide"
)

st.title("Data Exploration")
st.write(
    "Explore employee characteristics and attrition patterns "
    "using IBM HR Analytics dataset."
)

# ==========================================
# 2. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" /
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

df = load_data(DATA_PATH)

# ==========================================
# 3. DATASET INFORMATION
# ==========================================

st.header("Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Total Employees", f"{len(df):,}")
col2.metric("Total Variables", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")

st.divider()

# ==========================================
# 4. DESCRIPTIVE STATISTICS
# ==========================================

st.header("Descriptive Statistics")

st.write("Numerical Variables")

st.dataframe(
    df.describe().T,
    use_container_width=True
)

# ==========================================
# 5. ATTRITION DISTRIBUTION
# ==========================================

st.header("Attrition Distribution")

attrition_counts = df["Attrition"].value_counts()

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.countplot(
        data=df,
        x="Attrition",
        hue="Attrition",
        order=["No", "Yes"],
        palette="Set2",
        legend=False,
        ax=ax
    )

    ax.set_title("Employee Attrition Distribution")
    ax.set_xlabel("Attrition")
    ax.set_ylabel("Number of Employees")

    st.pyplot(fig)
    plt.close(fig)

with col2:
    attrition_percentage = (
        df["Attrition"]
        .value_counts(normalize=True)
        .mul(100)
    )

    st.write("**Attrition Percentage**")

    st.dataframe(
        attrition_percentage.rename(
            "Percentage (%)"
        ).round(2),
        use_container_width=True
    )

# ==========================================
# 6. NUMERICAL VARIABLE ANALYSIS
# ==========================================

st.divider()

st.header("Numerical Variable Analysis")

numeric_options = [
    "Age",
    "MonthlyIncome",
    "TotalWorkingYears",
    "YearsAtCompany",
    "DistanceFromHome"
]

selected_numeric = st.selectbox(
    "Select Numerical Variable",
    numeric_options
)

fig, ax = plt.subplots(figsize=(8, 4))

sns.histplot(
    data=df,
    x=selected_numeric,
    hue="Attrition",
    kde=True,
    element="step",
    stat="density",
    common_norm=False,
    ax=ax
)

ax.set_title(f"Distribution of {selected_numeric}")
st.pyplot(fig)
plt.close(fig)

# ==========================================
# 7. CATEGORICAL VARIABLE ANALYSIS
# ==========================================

st.divider()

st.header("Categorical Variable Analysis")

categorical_options = [
    "OverTime",
    "Gender",
    "MaritalStatus",
    "JobRole",
    "Department",
    "BusinessTravel",
    "EducationField"
]

selected_category = st.selectbox(
    "Select Categorical Variable",
    categorical_options
)

category_rate = (
    df.groupby(selected_category, observed=True)["Attrition"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
    .reset_index(name="Attrition Rate (%)")
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    data=category_rate,
    x="Attrition Rate (%)",
    y=selected_category,
    hue=selected_category,
    palette="viridis",
    legend=False,
    ax=ax
)

ax.set_title(
    f"Attrition Rate by {selected_category}"
)

ax.set_xlabel("Attrition Rate (%)")
ax.set_ylabel(selected_category)

st.pyplot(fig)
plt.close(fig)

st.dataframe(
    category_rate.round(2),
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 8. CORRELATION ANALYSIS
# ==========================================

st.divider()

st.header("Correlation Analysis")

numeric_df = df.select_dtypes(include="number")

fig, ax = plt.subplots(figsize=(14, 9))

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    center=0,
    annot=False,
    ax=ax
)

ax.set_title("Correlation Heatmap")

st.pyplot(fig)
plt.close(fig)

st.success("Data exploration completed successfully.")
