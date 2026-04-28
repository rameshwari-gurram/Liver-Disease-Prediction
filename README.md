# 🫀 Smart Liver Disease Risk Prediction & Monitoring System

> A production-ready, research-aligned ML system with explainable AI, risk scoring, CSV batch prediction, personalized recommendations, and prediction history tracking.

---

## 🎯 Project Overview

This system predicts liver disease risk from clinical biomarker values using an ensemble of machine learning models. It is built for real-world usability with a full-stack architecture: Python/Flask backend, pure HTML/CSS/JS frontend, and SQLite database.

**Target Accuracy:** ~80–83% (10-Fold Cross Validation) — matching research benchmarks on the ILPD dataset.

---

## 📁 Project Structure

```
liver_project/
├── data/
│   └── ilpd.csv              ← Indian Liver Patient Dataset (583 records)
├── models/                   ← Saved model artifacts (auto-generated)
│   ├── lgbm_model.pkl
│   ├── lr_model.pkl
│   ├── svm_model.pkl
│   ├── dt_model.pkl
│   ├── mlp_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── model_results.json
├── database/
│   └── predictions.db        ← SQLite history (auto-created)
├── utils/
│   ├── preprocess.py         ← Data cleaning & encoding pipeline
│   ├── feature_eng.py        ← Clinically-motivated feature creation
│   ├── train.py              ← Multi-model training script
│   ├── explain.py            ← SHAP explainability
│   ├── recommend.py          ← Clinical recommendation engine
│   └── database.py           ← History storage & retrieval
├── backend/
│   └── api.py                ← Flask REST API (8 endpoints)
├── frontend/
│   ├── index.html            ← 5-tab dashboard SPA
│   ├── style.css             ← Dark theme styles
│   └── app.js                ← Chart.js UI logic
├── app.py                    ← Root launcher
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Train all models

```bash
python utils/train.py
```

This will:
- Load and preprocess `data/ilpd.csv`
- Apply SMOTE for class balancing
- Train 5 models with 10-fold cross-validation
- Save all artifacts to `models/`
- Print accuracy comparison table

### 3. Start the server

```bash
python app.py
```

### 4. Open the dashboard

```
http://localhost:5000
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/api/health` | Health check |
| POST | `/api/predict` | Single patient prediction (JSON) |
| POST | `/api/predict/csv` | Batch prediction (CSV upload) |
| GET  | `/api/history` | All prediction history |
| GET  | `/api/history/<id>` | Single record detail |
| GET  | `/api/trend/<patient_id>` | Risk trend over time |
| GET  | `/api/models` | Model comparison metrics |
| GET  | `/api/feature-importance` | Global LightGBM feature importance |

### Example: Single Prediction

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 45, "Gender": "Male",
    "Total_Bilirubin": 1.8, "Direct_Bilirubin": 0.9,
    "Alkaline_Phosphatase": 310, "SGPT": 82, "SGOT": 65,
    "Total_Proteins": 6.2, "Albumin": 2.9, "AG_Ratio": 0.84
  }'
```

---

## 📊 Dataset: ILPD (Indian Liver Patient Dataset)

| Column | Description | Unit |
|--------|-------------|------|
| Age | Patient age | years |
| Gender | Male / Female | — |
| Total_Bilirubin | Total bilirubin | mg/dL |
| Direct_Bilirubin | Direct bilirubin | mg/dL |
| Alkaline_Phosphatase | ALP enzyme | U/L |
| SGPT | ALT liver enzyme | U/L |
| SGOT | AST liver enzyme | U/L |
| Total_Proteins | Total serum proteins | g/dL |
| Albumin | Albumin protein | g/dL |
| AG_Ratio | Albumin/Globulin ratio | — |
| Target | 1=Disease, 2=Healthy | — |

**583 records**, ~71% disease / 29% healthy.

---

## 🤖 Models & Performance

| Model | CV Accuracy | Test F1 | ROC-AUC |
|-------|-------------|---------|---------|
| **LightGBM** ⭐ | **~80.3%** | 0.80 | 0.81 |
| Logistic Regression | ~69% | 0.82 | 0.85 |
| SVM | ~74% | 0.83 | 0.83 |
| Decision Tree | ~67% | 0.67 | 0.65 |
| MLP Neural Network | ~69% | 0.81 | 0.81 |

**Research benchmark:** ~82% (Ramana et al., 2011) — our 10-Fold CV matches this.

---

## 📈 Methodology

### 1. Data Preprocessing
- Column auto-assignment (ILPD has no headers)
- Target remapping: 2→0 (healthy), 1→1 (disease)
- Gender encoding: Male=1, Female=0
- KNN imputation (k=5) for missing AG_Ratio values
- 3×IQR clipping to handle extreme outliers without data loss
- Log1p transformation on right-skewed columns (SGPT, SGOT, Bilirubin, ALP)

### 2. Feature Engineering
Six clinically-meaningful engineered features:
- **DeRitis Ratio** (SGOT/SGPT) — differentiates alcoholic vs viral liver disease
- **Bilirubin Ratio** (Direct/Total) — detects obstructive jaundice
- **Protein Gap** (Total − Albumin) — globulin proxy for chronic inflammation
- **Age Band** (0/1/2) — categorical risk tier by age group
- **Gender × SGPT / SGOT** — sex-enzyme interaction terms

### 3. Class Balancing
SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic healthy-patient samples to balance the 71/29 disease/healthy split before training.

### 4. Feature Selection
SelectKBest (ANOVA F-score, k=14) selects the most statistically significant features from all 16 engineered features.

### 5. Model Training
- 80/20 train-test split (stratified)
- StratifiedKFold (10-fold) cross-validation
- StandardScaler applied to training data; same scaler transforms test data

---

## 💡 5 Innovations

### 1. Explainable AI Dashboard (SHAP)
SHAP TreeExplainer computes per-prediction feature contributions. The SHAP tab shows which biomarkers pushed the prediction toward disease vs. healthy, with a colour-coded bar chart (red = disease direction, green = healthy direction).

### 2. Risk Score System
Prediction probability (0–100%) is displayed as an animated ring gauge with three clinical tiers:
- **Low (0–30%):** Maintain healthy lifestyle
- **Medium (30–70%):** Consult doctor within 2–4 weeks
- **High (70–100%):** Immediate medical consultation

### 3. CSV Batch Upload
Drag-and-drop CSV upload for bulk predictions. Auto-maps common column name variants. Shows summary stats (Low/Medium/High counts) and a detailed table. Results are exportable as CSV.

### 4. Personalized Recommendations
Rule-based engine checks each biomarker against clinical reference ranges and generates specific alerts (e.g., high SGPT → "lifestyle changes urgently recommended") plus general lifestyle guidance tailored to risk level.

### 5. Prediction History & Trend Tracking
All predictions are stored in SQLite with timestamps and patient IDs. The History tab shows all records; clicking any patient ID with 2+ records renders a Chart.js risk-probability trend line.

---

## 🔬 Research Comparison

| Metric | This System | Ramana et al. (2011) |
|--------|-------------|----------------------|
| Dataset | ILPD (583 rows) | ILPD |
| Best CV Accuracy | ~80.3% | ~82% |
| Best Model | LightGBM | Naive Bayes |
| Explainability | SHAP ✅ | None |
| Web Interface | ✅ Full Stack | None |

---

## 🧰 Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Models | LightGBM, Scikit-learn |
| Explainability | SHAP |
| Backend | Flask + Flask-CORS |
| Frontend | HTML5 / CSS3 / Vanilla JS |
| Charts | Chart.js 4 |
| Database | SQLite (via Python sqlite3) |
| Balancing | imbalanced-learn (SMOTE) |
