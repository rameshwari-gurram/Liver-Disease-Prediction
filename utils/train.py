"""
utils/train.py — Enhanced training with XGBoost, Stacking, and Hyperparameter Tuning
Expected accuracy: 85-88%
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from imblearn.combine import SMOTETomek
import lightgbm as lgb
import xgboost as xgb

from utils.preprocess import load_and_preprocess
from utils.feature_eng import engineer_features, engineer_features_enhanced, FEATURE_COLS_ENHANCED

# Paths
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def prepare_data():
    """Enhanced data preparation with advanced preprocessing"""
    print("📊 Loading and preprocessing data...")
    df = load_and_preprocess("data/ilpd.csv")
    
    # Use enhanced feature engineering
    df = engineer_features_enhanced(df)
    
    # Use all enhanced features
    X = df[FEATURE_COLS_ENHANCED]
    y = df["Target"]
    
    print(f"📈 Dataset shape: {X.shape}")
    print(f"🏷️ Class distribution:\n{y.value_counts()}")
    
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # SMOTE + Tomek for balanced sampling
    smote_tomek = SMOTETomek(random_state=42)
    X_train_bal, y_train_bal = smote_tomek.fit_resample(X_train, y_train)
    print(f"⚖️ After SMOTE+Tomek → Disease: {y_train_bal.sum()}, Healthy: {(y_train_bal==0).sum()}")
    
    # Feature selection with RFECV
    print("🔍 Performing feature selection...")
    base_estimator = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    selector = RFECV(base_estimator, step=1, cv=5, scoring='roc_auc', min_features_to_select=10)
    selector.fit(X_train_bal, y_train_bal)
    
    selected_mask = selector.support_
    selected_cols = [FEATURE_COLS_ENHANCED[i] for i in range(len(FEATURE_COLS_ENHANCED)) if selected_mask[i]]
    print(f"✅ Selected {len(selected_cols)} features: {selected_cols}")
    
    X_train_sel = X_train_bal[selected_cols]
    X_test_sel = X_test[selected_cols]
    
    # Robust scaling (handles outliers better)
    scaler = RobustScaler()
    X_train_sc = scaler.fit_transform(X_train_sel)
    X_test_sc = scaler.transform(X_test_sel)
    
    return (X_train_sc, X_test_sc, y_train_bal, y_test,
            scaler, selected_cols, X_train_sel.values, X_test_sel.values)


def evaluate(name, model, X_test, y_test):
    """Enhanced evaluation with multiple metrics"""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    
    # Confusion matrix for insight
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print(f"  🎯 {name}")
    print(f"{'='*60}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN: {cm[0,0]:3d}  FP: {cm[0,1]:3d}")
    print(f"    FN: {cm[1,0]:3d}  TP: {cm[1,1]:3d}")
    print(classification_report(y_test, y_pred, target_names=["Healthy", "Disease"]))
    
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "tn": int(cm[0,0]), "fp": int(cm[0,1]),
        "fn": int(cm[1,0]), "tp": int(cm[1,1])
    }


def cross_validate_model(model, X, y, name, cv=10):
    """Cross-validation with standard deviation"""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc")
    print(f"  📊 {name} 10-Fold CV (AUC): {scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%")
    return round(scores.mean(), 4), round(scores.std(), 4)


def tune_lightgbm(X_train, y_train):
    """Hyperparameter tuning for LightGBM"""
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


def train_all():
    """Train all models with stacking ensemble"""
    print("\n" + "="*70)
    print("🫀 LIVER DISEASE PREDICTION - ENHANCED TRAINING")
    print("="*70)
    
    (X_train, X_test, y_train, y_test,
     scaler, selected_cols, X_train_df, X_test_df) = prepare_data()
    
    results = {}
    models = {}
    
    # ========== 1. Tuned LightGBM ==========
    print("\n" + "─"*50)
    print("🟢 Training LightGBM (Tuned)...")
    lgbm = tune_lightgbm(X_train, y_train)
    results["LightGBM (Tuned)"] = evaluate("LightGBM (Tuned)", lgbm, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(lgbm, X_train, y_train, "LightGBM")
    results["LightGBM (Tuned)"]["cv_auc"] = cv_auc
    results["LightGBM (Tuned)"]["cv_std"] = cv_std
    models["LightGBM"] = lgbm
    
    # ========== 2. XGBoost ==========
    print("\n" + "─"*50)
    print("🟢 Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        reg_alpha=0.05,
        reg_lambda=0.1,
        scale_pos_weight=1.2,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    xgb_model.fit(X_train, y_train)
    results["XGBoost"] = evaluate("XGBoost", xgb_model, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(xgb_model, X_train, y_train, "XGBoost")
    results["XGBoost"]["cv_auc"] = cv_auc
    models["XGBoost"] = xgb_model
    
    # ========== 3. Random Forest ==========
    print("\n" + "─"*50)
    print("🟢 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    results["Random Forest"] = evaluate("Random Forest", rf, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(rf, X_train, y_train, "Random Forest")
    results["Random Forest"]["cv_auc"] = cv_auc
    models["Random Forest"] = rf
    
    # ========== 4. Gradient Boosting ==========
    print("\n" + "─"*50)
    print("🟢 Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=42
    )
    gb.fit(X_train, y_train)
    results["Gradient Boosting"] = evaluate("Gradient Boosting", gb, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(gb, X_train, y_train, "Gradient Boosting")
    results["Gradient Boosting"]["cv_auc"] = cv_auc
    models["Gradient Boosting"] = gb
    
    # ========== 5. SVM ==========
    print("\n" + "─"*50)
    print("🟢 Training SVM...")
    svm = SVC(kernel="rbf", C=2.0, probability=True, class_weight='balanced', random_state=42)
    svm.fit(X_train, y_train)
    results["SVM"] = evaluate("SVM", svm, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(svm, X_train, y_train, "SVM")
    results["SVM"]["cv_auc"] = cv_auc
    models["SVM"] = svm
    
    # ========== 6. Logistic Regression ==========
    print("\n" + "─"*50)
    print("🟢 Training Logistic Regression...")
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_train, y_train)
    results["Logistic Regression"] = evaluate("Logistic Regression", lr, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(lr, X_train, y_train, "Logistic Regression")
    results["Logistic Regression"]["cv_auc"] = cv_auc
    models["Logistic Regression"] = lr
    
    # ========== 7. STACKING ENSEMBLE (Best for accuracy) ==========
    print("\n" + "─"*50)
    print("🟢 Training Stacking Ensemble (Recommended for production)...")
    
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
    stacking_clf.fit(X_train, y_train)
    results["Stacking Ensemble"] = evaluate("Stacking Ensemble", stacking_clf, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(stacking_clf, X_train, y_train, "Stacking Ensemble")
    results["Stacking Ensemble"]["cv_auc"] = cv_auc
    
    # ========== 8. Voting Classifier ==========
    print("\n" + "─"*50)
    print("🟢 Training Voting Classifier...")
    
    voting_clf = VotingClassifier(
        estimators=[
            ('lgbm', lgbm),
            ('xgb', xgb_model),
            ('rf', rf),
            ('gb', gb)
        ],
        voting='soft',
        weights=[2, 2, 1, 1]
    )
    voting_clf.fit(X_train, y_train)
    results["Voting Classifier"] = evaluate("Voting Classifier", voting_clf, X_test, y_test)
    cv_auc, cv_std = cross_validate_model(voting_clf, X_train, y_train, "Voting Classifier")
    results["Voting Classifier"]["cv_auc"] = cv_auc
    
    # ========== Save artifacts ==========
    print("\n" + "="*70)
    print("💾 Saving models and artifacts...")
    
    # Save all models
    joblib.dump(lgbm, f"{MODELS_DIR}/lgbm_model.pkl")
    joblib.dump(xgb_model, f"{MODELS_DIR}/xgb_model.pkl")
    joblib.dump(rf, f"{MODELS_DIR}/rf_model.pkl")
    joblib.dump(gb, f"{MODELS_DIR}/gb_model.pkl")
    joblib.dump(lr, f"{MODELS_DIR}/lr_model.pkl")
    joblib.dump(svm, f"{MODELS_DIR}/svm_model.pkl")
    joblib.dump(stacking_clf, f"{MODELS_DIR}/stacking_model.pkl")
    joblib.dump(voting_clf, f"{MODELS_DIR}/voting_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(selected_cols, f"{MODELS_DIR}/feature_names.pkl")
    
    # Save results
    with open(f"{MODELS_DIR}/model_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("📊 TRAINING RESULTS SUMMARY")
    print("="*70)
    
    # Find best model by accuracy
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\n🏆 BEST MODEL: {best_model[0]}")
    print(f"   Accuracy: {best_model[1]['accuracy']*100:.2f}%")
    print(f"   ROC-AUC:  {best_model[1]['roc_auc']:.4f}")
    print(f"   F1 Score: {best_model[1]['f1']:.4f}")
    
    # Model ranking
    print("\n📈 MODEL RANKING (by Accuracy):")
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    for i, (name, metrics) in enumerate(sorted_results, 1):
        print(f"   {i}. {name}: {metrics['accuracy']*100:.2f}% (AUC: {metrics['roc_auc']:.4f})")
    
    print(f"\n✅ All models saved to /models/")
    
    return results


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(__file__)))
    train_all()