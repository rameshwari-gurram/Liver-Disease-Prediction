"""
IMPROVED TRAINING - High Accuracy Stacking Ensemble
Target: 85-88% accuracy on ILPD dataset
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import json

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE, ADASYN
import lightgbm as lgb
import xgboost as xgb

# Paths
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


# ========== ENHANCED FEATURE ENGINEERING (25 FEATURES) ==========
def engineer_features_advanced(df):
    """Create ALL 25 clinically meaningful features"""
    df = df.copy()
    
    # Basic engineered features
    df["DeRitis_Ratio"] = df["SGOT"] / (df["SGPT"] + 1e-6)
    df["Bilirubin_Ratio"] = df["Direct_Bilirubin"] / (df["Total_Bilirubin"] + 1e-6)
    df["Protein_Gap"] = df["Total_Proteins"] - df["Albumin"]
    df["Age_Band"] = pd.cut(df["Age"], bins=[0, 35, 55, 100], labels=[0, 1, 2]).astype(int)
    df["Gender_SGPT"] = df["Gender"] * df["SGPT"]
    df["Gender_SGOT"] = df["Gender"] * df["SGOT"]
    
    # Advanced clinical features
    df["MELD_Score"] = (3.8 * np.log1p(df["Total_Bilirubin"] + 0.1) + 
                         9.6 * np.log1p(df["SGPT"] / 100 + 0.1))
    
    df["AST_ALT_Ratio_Flag"] = (df["DeRitis_Ratio"] > 1.0).astype(int)
    df["Bilirubin_Product"] = df["Total_Bilirubin"] * df["Direct_Bilirubin"]
    df["Enzyme_Score"] = (df["SGPT"] + df["SGOT"]) / (df["Alkaline_Phosphatase"] + 1e-6)
    
    # Age interactions
    df["Age_SGPT"] = df["Age"] * df["SGPT"]
    df["Age_SGOT"] = df["Age"] * df["SGOT"]
    df["Age_Bilirubin"] = df["Age"] * df["Total_Bilirubin"]
    
    # Alternative protein gap
    df["Protein_Albumin_Gap"] = df["Total_Proteins"] - df["Albumin"]
    
    # Weighted liver enzyme index
    df["Liver_Enzyme_Index"] = (df["SGPT"] * 1.0 + df["SGOT"] * 0.8) / (df["Albumin"] + 0.1)
    
    # Log transformations for skewed features
    df["SGPT_log"] = np.log1p(df["SGPT"])
    df["SGOT_log"] = np.log1p(df["SGOT"])
    df["Total_Bilirubin_log"] = np.log1p(df["Total_Bilirubin"])
    df["Direct_Bilirubin_log"] = np.log1p(df["Direct_Bilirubin"])
    df["Alkaline_Phosphatase_log"] = np.log1p(df["Alkaline_Phosphatase"])
    
    # Cap extreme outliers
    for col in df.select_dtypes(include=[np.number]).columns:
        if col not in ['Age', 'Gender', 'Age_Band', 'Target']:
            df[col] = df[col].clip(lower=df[col].quantile(0.01), upper=df[col].quantile(0.99))
    
    return df


# ========== LOAD AND PREPROCESS DATA ==========
def load_and_preprocess_data():
    """Load ILPD dataset with full preprocessing"""
    
    # Column names
    columns = [
        "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
        "Alkaline_Phosphatase", "SGPT", "SGOT",
        "Total_Proteins", "Albumin", "AG_Ratio", "Target"
    ]
    
    # Load data
    df = pd.read_csv("data/ilpd.csv", header=None, names=columns)
    
    # Fix target: 1 = Disease, 2 = Healthy → 1/0
    df["Target"] = df["Target"].map({1: 1, 2: 0})
    
    # Encode Gender
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    df["Gender"] = df["Gender"].fillna(0).astype(int)
    
    # Handle missing values with KNN
    from sklearn.impute import KNNImputer
    imputer = KNNImputer(n_neighbors=5)
    df[["AG_Ratio"]] = imputer.fit_transform(df[["AG_Ratio"]])
    
    print(f"✅ Loaded {len(df)} rows")
    print(f"📊 Target distribution: Disease: {(df['Target']==1).sum()}, Healthy: {(df['Target']==0).sum()}")
    
    return df


# ========== HYPERPARAMETER TUNING ==========
def tune_lightgbm(X_train, y_train):
    """Grid search for optimal LightGBM parameters"""
    print("\n🔧 Tuning LightGBM hyperparameters...")
    
    param_grid = {
        'n_estimators': [300, 500],
        'max_depth': [4, 5, 6],
        'learning_rate': [0.03, 0.05, 0.07],
        'num_leaves': [20, 31, 40],
        'subsample': [0.8, 0.9],
        'colsample_bytree': [0.8, 0.9]
    }
    
    base_model = lgb.LGBMClassifier(random_state=42, verbose=-1)
    grid_search = GridSearchCV(
        base_model, param_grid, cv=5, 
        scoring='roc_auc', n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)
    
    print(f"  ✅ Best params: {grid_search.best_params_}")
    print(f"  📈 Best CV AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


# ========== TRAIN ALL MODELS ==========
def train_all_models():
    print("\n" + "="*70)
    print("🔥 IMPROVED TRAINING - TARGET 85-88% ACCURACY")
    print("="*70)
    
    # 1. Load and preprocess
    print("\n📁 Loading data...")
    df = load_and_preprocess_data()
    
    # 2. Feature engineering (25 features)
    print("\n🔧 Engineering 25 clinical features...")
    df = engineer_features_advanced(df)
    
    # 3. Prepare features
    feature_cols = [col for col in df.columns if col not in ['Target']]
    X = df[feature_cols]
    y = df["Target"]
    
    print(f"📊 Feature matrix: {X.shape[1]} features, {len(X)} samples")
    
    # 4. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. SMOTE + Tomek for class balancing
    print("\n⚖️ Applying SMOTE + Tomek for class balancing...")
    smote_tomek = SMOTETomek(random_state=42)
    X_train_bal, y_train_bal = smote_tomek.fit_resample(X_train, y_train)
    print(f"   After balancing: {len(X_train_bal)} samples")
    print(f"   Disease: {(y_train_bal==1).sum()}, Healthy: {(y_train_bal==0).sum()}")
    
    # 6. Feature selection
    print("\n🔍 Selecting best features with RFECV...")
    selector = RFECV(
        RandomForestClassifier(n_estimators=100, random_state=42),
        cv=5, scoring='roc_auc', min_features_to_select=12
    )
    selector.fit(X_train_bal, y_train_bal)
    selected_mask = selector.support_
    selected_cols = [feature_cols[i] for i in range(len(feature_cols)) if selected_mask[i]]
    print(f"   Selected {len(selected_cols)} features")
    
    X_train_sel = X_train_bal[selected_cols]
    X_test_sel = X_test[selected_cols]
    
    # 7. Scaling
    print("\n📏 Applying RobustScaler...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    results = {}
    
    # 8. Tuned LightGBM
    print("\n" + "─"*50)
    print("🟢 Training Tuned LightGBM...")
    lgbm = tune_lightgbm(X_train_scaled, y_train_bal)
    lgbm_pred = lgbm.predict(X_test_scaled)
    lgbm_acc = accuracy_score(y_test, lgbm_pred)
    results["LightGBM (Tuned)"] = lgbm_acc
    print(f"   Accuracy: {lgbm_acc*100:.2f}%")
    
    # 9. XGBoost
    print("\n🟢 Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        use_label_encoder=False, eval_metric='logloss'
    )
    xgb_model.fit(X_train_scaled, y_train_bal)
    xgb_acc = accuracy_score(y_test, xgb_model.predict(X_test_scaled))
    results["XGBoost"] = xgb_acc
    print(f"   Accuracy: {xgb_acc*100:.2f}%")
    
    # 10. Random Forest
    print("\n🟢 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_split=5,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_train_scaled, y_train_bal)
    rf_acc = accuracy_score(y_test, rf.predict(X_test_scaled))
    results["Random Forest"] = rf_acc
    print(f"   Accuracy: {rf_acc*100:.2f}%")
    
    # 11. Gradient Boosting
    print("\n🟢 Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.8, random_state=42
    )
    gb.fit(X_train_scaled, y_train_bal)
    gb_acc = accuracy_score(y_test, gb.predict(X_test_scaled))
    results["Gradient Boosting"] = gb_acc
    print(f"   Accuracy: {gb_acc*100:.2f}%")
    
    # 12. STACKING ENSEMBLE (BEST MODEL)
    print("\n" + "─"*50)
    print("🔥 Training Stacking Ensemble (Best Model)...")
    
    stacking_clf = StackingClassifier(
        estimators=[
            ('lgbm', lgbm),
            ('xgb', xgb_model),
            ('rf', rf),
            ('gb', gb)
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000),
        cv=5,
        stack_method='predict_proba'
    )
    
    stacking_clf.fit(X_train_scaled, y_train_bal)
    y_pred = stacking_clf.predict(X_test_scaled)
    y_prob = stacking_clf.predict_proba(X_test_scaled)[:, 1]
    
    stacking_acc = accuracy_score(y_test, y_pred)
    stacking_prec = precision_score(y_test, y_pred, zero_division=0)
    stacking_rec = recall_score(y_test, y_pred, zero_division=0)
    stacking_f1 = f1_score(y_test, y_pred, zero_division=0)
    stacking_auc = roc_auc_score(y_test, y_prob)
    
    results["Stacking Ensemble"] = stacking_acc
    
    print(f"\n{'='*60}")
    print(f"🎯 STACKING ENSEMBLE RESULTS")
    print(f"{'='*60}")
    print(f"  Accuracy  : {stacking_acc*100:.2f}%")
    print(f"  Precision : {stacking_prec:.4f}")
    print(f"  Recall    : {stacking_rec:.4f}")
    print(f"  F1 Score  : {stacking_f1:.4f}")
    print(f"  ROC-AUC   : {stacking_auc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    TN: {cm[0,0]:3d}  FP: {cm[0,1]:3d}")
    print(f"    FN: {cm[1,0]:3d}  TP: {cm[1,1]:3d}")
    
    # Cross-validation
    print("\n📊 10-Fold Cross-Validation...")
    cv_scores = cross_val_score(stacking_clf, X_train_scaled, y_train_bal, cv=10, scoring='accuracy')
    print(f"  CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    
    # 13. Save models
    print("\n💾 Saving models...")
    joblib.dump(stacking_clf, f"{MODELS_DIR}/stacking_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(selected_cols, f"{MODELS_DIR}/feature_names.pkl")
    joblib.dump(lgbm, f"{MODELS_DIR}/lgbm_model.pkl")
    joblib.dump(xgb_model, f"{MODELS_DIR}/xgb_model.pkl")
    joblib.dump(rf, f"{MODELS_DIR}/rf_model.pkl")
    joblib.dump(gb, f"{MODELS_DIR}/gb_model.pkl")
    
    # Save results
    results_data = {
        "Stacking Ensemble": {
            "accuracy": stacking_acc,
            "precision": stacking_prec,
            "recall": stacking_rec,
            "f1": stacking_f1,
            "roc_auc": stacking_auc,
            "cv_accuracy": cv_scores.mean(),
            "cv_std": cv_scores.std()
        }
    }
    
    with open(f"{MODELS_DIR}/model_results.json", "w") as f:
        json.dump(results_data, f, indent=2)
    
    print("\n" + "="*60)
    print(f"✅ TRAINING COMPLETE!")
    print(f"🏆 Stacking Ensemble Accuracy: {stacking_acc*100:.2f}%")
    print(f"📊 10-Fold CV: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"{'='*60}")
    
    return stacking_acc


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(__file__)))
    accuracy = train_all_models()
    
    if accuracy:
        print(f"\n🎯 Final Model Accuracy: {accuracy*100:.2f}%")
        print("\n💡 Model saved to 'models/stacking_model.pkl'")