

"""
utils/preprocess.py
Full preprocessing pipeline for ILPD (Indian Liver Patient Dataset) - ENHANCED
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer


COLUMN_NAMES = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphatase", "SGPT", "SGOT",
    "Total_Proteins", "Albumin", "AG_Ratio", "Target"
]

# CHANGED: Only log-transform highly skewed columns (keep original for most)
LOG_COLS = ["SGPT", "SGOT"]  # Reduced from 5 columns

NUMERIC_COLS = [
    "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphatase", "SGPT", "SGOT",
    "Total_Proteins", "Albumin", "AG_Ratio"
]


def load_and_preprocess(filepath="data/ilpd.csv"):
    """
    Full preprocessing pipeline - ENHANCED VERSION
    Steps:
      1. Load + assign column names
      2. Fix target (2→0 for healthy)
      3. Encode Gender
      4. KNN impute missing AG_Ratio
      5. IQR outlier removal with gentler clipping
      6. Log-transform only highly skewed columns
    """
    # 1. Load
    df = pd.read_csv(filepath, header=None)
    df.columns = COLUMN_NAMES

    # 2. Fix target: 1 = Disease, 2 = Healthy → remap to 1/0
    df["Target"] = df["Target"].map({1: 1, 2: 0})

    # 3. Encode Gender
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    df["Gender"] = df["Gender"].fillna(0).astype(int)

    # 4. KNN impute AG_Ratio (only column with missing values)
    imputer = KNNImputer(n_neighbors=5)
    df[["AG_Ratio"]] = imputer.fit_transform(df[["AG_Ratio"]])

    # 5. Clip extreme outliers (5×IQR instead of 3×IQR - gentler)
    for col in NUMERIC_COLS:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 5.0 * IQR  # Changed from 3.0 to 5.0
        upper = Q3 + 5.0 * IQR  # Changed from 3.0 to 5.0
        df[col] = df[col].clip(lower, upper)

    # 6. Log-transform only highly skewed columns
    for col in LOG_COLS:
        df[col] = np.log1p(df[col])

    print(f"✅ Preprocessed: {len(df)} rows, {df.columns.tolist()}")
    print(f"📊 Target distribution: {df['Target'].value_counts().to_dict()}")
    return df


def preprocess_single(raw: dict) -> dict:
    """
    Preprocess a single patient record (dict) for inference.
    Applies the same log transforms & feature engineering.
    """
    d = raw.copy()
    d["Gender"] = 1 if str(d.get("Gender", "")).lower() == "male" else 0
    for col in LOG_COLS:
        if col in d:
            d[col] = np.log1p(float(d[col]))
    return d
