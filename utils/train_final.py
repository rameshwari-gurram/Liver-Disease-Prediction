# train_final.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer # <-- ADDED: For handling NaN values
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.combine import SMOTETomek
import lightgbm as lgb
import xgboost as xgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🔥 FINAL TRAINING - WITH EXPLICIT MISSING VALUE HANDLING")
print("="*60)

# ========== STEP 1: LOAD DATA ==========
print("\n📁 Loading ILPD dataset...")

columns = ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin',
           'Alkaline_Phosphatase', 'SGPT', 'SGOT', 'Total_Proteins',
           'Albumin', 'AG_Ratio', 'Target']

df = pd.read_csv('data/ilpd.csv', header=None, names=columns)

# Fix target
df['Target'] = df['Target'].map({1: 1, 2: 0})
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# ========== STEP 2: CREATE 25 FEATURES ==========
print("\n🔧 Creating 25 clinical features...")

def create_all_features(df):
    df = df.copy()
    df['DeRitis_Ratio'] = df['SGOT'] / (df['SGPT'] + 1)
    df['Bilirubin_Ratio'] = df['Direct_Bilirubin'] / (df['Total_Bilirubin'] + 0.1)
    df['Protein_Gap'] = df['Total_Proteins'] - df['Albumin']
    df['Age_Band'] = (df['Age'] > 50).astype(int)
    df['Gender_SGPT'] = df['Gender'] * df['SGPT']
    df['Gender_SGOT'] = df['Gender'] * df['SGOT']
    df['MELD'] = (3.8 * np.log1p(df['Total_Bilirubin'])) + (9.6 * np.log1p(df['SGPT']/100))
    df['AST_ALT_High'] = (df['DeRitis_Ratio'] > 1.3).astype(int)
    df['Enzyme_Total'] = (df['SGPT'] + df['SGOT']) / (df['Alkaline_Phosphatase'] + 1)
    df['Age_SGPT'] = df['Age'] * df['SGPT']
    df['Age_SGOT'] = df['Age'] * df['SGOT']
    df['Age_Bili'] = df['Age'] * df['Total_Bilirubin']
    df['Bili_Product'] = df['Total_Bilirubin'] * df['Direct_Bilirubin']
    df['SGPT_log'] = np.log1p(df['SGPT'])
    df['SGOT_log'] = np.log1p(df['SGOT'])
    df['Bili_log'] = np.log1p(df['Total_Bilirubin'])
    return df

df = create_all_features(df)

feature_cols = [c for c in df.columns if c != 'Target']
X = df[feature_cols]
y = df['Target']

print(f"✅ Created {len(feature_cols)} features")
print(f"   Total samples: {len(X)}")

# ========== STEP 3: HANDLE MISSING VALUES (CRITICAL FIX) ==========
print("\n🛠️ Handling any missing values in the dataset...")

# Check for NaN values before imputation
nan_cols_X = X.columns[X.isna().any()].tolist()
nan_in_y = y.isna().any()

if nan_cols_X:
    print(f"   ⚠️ Found missing values in columns: {nan_cols_X}")
if nan_in_y:
    print("   ⚠️ Found missing values in the target variable (y).")

# Use SimpleImputer to fill all NaNs with the median of each column
# This is the fix for the error you encountered
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# Convert the imputed array back to a DataFrame
X = pd.DataFrame(X_imputed, columns=feature_cols)

# Drop any rows where the target (y) is still NaN, if any
if y.isna().any():
    print(f"   ⚠️ Dropping {y.isna().sum()} rows with NaN target.")
    valid_indices = ~y.isna()
    X = X.loc[valid_indices]
    y = y.loc[valid_indices]

# Force y to be integer type (0 and 1)
y = y.astype(int)

print(f"✅ Missing values handled. Final dataset shape: {X.shape}")
print(f"📊 Final target distribution: Disease: {(y==1).sum()}, Healthy: {(y==0).sum()}")

# ========== STEP 4: TRAIN/TEST SPLIT ==========
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Training: {len(X_train)} samples")
print(f"📊 Testing: {len(X_test)} samples")

# ========== STEP 5: BALANCE WITH SMOTE-TOMEK (NOW SAFE) ==========
print("\n⚖️ Applying SMOTE + Tomek for class balancing...")
smote = SMOTETomek(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f"   After balancing: {len(X_train_bal)} samples")
print(f"   Disease: {(y_train_bal==1).sum()}, Healthy: {(y_train_bal==0).sum()}")

# ========== STEP 6: SCALE FEATURES ==========
print("\n📏 Scaling features...")
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)

# ========== STEP 7: TRAIN MODELS & STACKING ENSEMBLE ==========
print("\n🤖 Training models...")

lgbm = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, max_depth=5,
                          num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                          class_weight='balanced', random_state=42, verbose=-1)

xgb_model = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                              subsample=0.8, colsample_bytree=0.8, random_state=42,
                              use_label_encoder=False, eval_metric='logloss')

rf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight='balanced',
                            random_state=42, n_jobs=-1)

gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                random_state=42)

print("   Training LightGBM...")
lgbm.fit(X_train_scaled, y_train_bal)
print("   Training XGBoost...")
xgb_model.fit(X_train_scaled, y_train_bal)
print("   Training Random Forest...")
rf.fit(X_train_scaled, y_train_bal)
print("   Training Gradient Boosting...")
gb.fit(X_train_scaled, y_train_bal)

print("\n🔥 Creating Stacking Ensemble...")
stacking = StackingClassifier(
    estimators=[('lgbm', lgbm), ('xgb', xgb_model), ('rf', rf), ('gb', gb)],
    final_estimator=LogisticRegression(C=1.0, max_iter=1000),
    cv=5, stack_method='predict_proba'
)
stacking.fit(X_train_scaled, y_train_bal)

# ========== STEP 8: EVALUATE ==========
print("\n" + "="*60)
print("📊 EVALUATION RESULTS")
print("="*60)

y_pred = stacking.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 STACKING ENSEMBLE ACCURACY: {accuracy*100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Healthy', 'Disease']))

# ========== STEP 9: SAVE MODEL ==========
print("\n💾 Saving model...")
os.makedirs('models', exist_ok=True)
joblib.dump(stacking, 'models/stacking_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(feature_cols, 'models/feature_names.pkl')
joblib.dump(imputer, 'models/imputer.pkl') # <-- ALSO SAVE THE IMPUTER

print("\n✅ Model, Scaler, and Imputer saved to 'models/' folder.")
print(f"\n🏆 FINAL ACCURACY: {accuracy*100:.2f}%")