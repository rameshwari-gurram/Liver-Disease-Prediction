"""
utils/feature_eng.py
Enhanced clinically motivated feature engineering for liver disease prediction.
"""

import pandas as pd
import numpy as np

# Existing basic features
FEATURE_COLS = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphatase", "SGPT", "SGOT",
    "Total_Proteins", "Albumin", "AG_Ratio",
    "DeRitis_Ratio", "Bilirubin_Ratio", "Protein_Gap",
    "Age_Band", "Gender_SGPT", "Gender_SGOT"
]

# Enhanced features (add these)
ENHANCED_FEATURES = [
    "MELD_Score", "AST_ALT_Ratio_Flag", "Bilirubin_Product",
    "Enzyme_Score", "Age_SGPT", "Age_SGOT", "Age_Bilirubin",
    "Protein_Albumin_Gap", "Liver_Enzyme_Index"
]

FEATURE_COLS_ENHANCED = FEATURE_COLS + ENHANCED_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create 6 engineered features from raw/preprocessed data:
      1. DeRitis_Ratio   – AST/ALT ratio (SGOT/SGPT)
      2. Bilirubin_Ratio – Direct/Total bilirubin
      3. Protein_Gap     – Total_Proteins - Albumin (globulin proxy)
      4. Age_Band        – Risk tier (0=young,1=mid,2=old)
      5. Gender_SGPT     – Interaction: sex × liver enzyme
      6. Gender_SGOT     – Interaction: sex × liver enzyme
    """
    df = df.copy()

    df["DeRitis_Ratio"]   = df["SGOT"] / (df["SGPT"] + 1e-6)
    df["Bilirubin_Ratio"] = df["Direct_Bilirubin"] / (df["Total_Bilirubin"] + 1e-6)
    df["Protein_Gap"]     = df["Total_Proteins"] - df["Albumin"]
    df["Age_Band"]        = pd.cut(
        df["Age"], bins=[0, 35, 55, 100], labels=[0, 1, 2]
    ).astype(int)
    df["Gender_SGPT"]     = df["Gender"] * df["SGPT"]
    df["Gender_SGOT"]     = df["Gender"] * df["SGOT"]

    return df


def engineer_features_enhanced(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create enhanced features including clinical scores:
      1. MELD_Score - Prognostic score for liver disease
      2. AST_ALT_Ratio_Flag - Binary indicator (DeRitis > 1 = worse prognosis)
      3. Bilirubin_Product - Interaction of total and direct bilirubin
      4. Enzyme_Score - Combined enzyme elevation score
      5. Age_SGPT - Age-enzyme interaction
      6. Age_SGOT - Age-enzyme interaction
      7. Age_Bilirubin - Age-bilirubin interaction
      8. Protein_Albumin_Gap - Alternative protein measure
      9. Liver_Enzyme_Index - Weighted combination of enzymes
    """
    df = engineer_features(df)  # Start with basic features
    
    # 1. Simplified MELD score (prognostic for liver disease)
    # MELD = 3.8ln(bilirubin) + 11.2ln(INR) + 9.6ln(creatinine)
    # Simplified version without INR and creatinine
    df["MELD_Score"] = (3.8 * np.log1p(df["Total_Bilirubin"] + 0.1) + 
                         9.6 * np.log1p(df["SGPT"] / 100 + 0.1))
    
    # 2. DeRitis ratio indicator ( >1 suggests alcoholic liver disease)
    df["AST_ALT_Ratio_Flag"] = (df["DeRitis_Ratio"] > 1.0).astype(int)
    
    # 3. Bilirubin product (both forms elevated indicates cholestasis)
    df["Bilirubin_Product"] = df["Total_Bilirubin"] * df["Direct_Bilirubin"]
    
    # 4. Combined enzyme score
    # Normalize and combine enzyme values
    df["Enzyme_Score"] = (df["SGPT"] + df["SGOT"]) / (df["Alkaline_Phosphatase"] + 1e-6)
    
    # 5-7. Age interactions (older patients have reduced liver reserve)
    df["Age_SGPT"] = df["Age"] * df["SGPT"]
    df["Age_SGOT"] = df["Age"] * df["SGOT"]
    df["Age_Bilirubin"] = df["Age"] * df["Total_Bilirubin"]
    
    # 8. Alternative protein gap
    df["Protein_Albumin_Gap"] = df["Total_Proteins"] - df["Albumin"]
    
    # 9. Weighted liver enzyme index (clinical significance)
    # SGOT elevation is slightly less specific than SGPT for liver
    df["Liver_Enzyme_Index"] = (df["SGPT"] * 1.0 + df["SGOT"] * 0.8) / (df["Albumin"] + 0.1)
    
    # Cap extreme values to prevent outliers
    for col in ENHANCED_FEATURES:
        if col in df.columns:
            df[col] = df[col].clip(lower=df[col].quantile(0.01), 
                                   upper=df[col].quantile(0.99))
    
    return df