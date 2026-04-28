"""
app.py - Main Flask Application for Liver Disease Prediction
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import joblib
import io

# ========== CONFIGURATION ==========
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_FOLDER = os.path.join(PROJECT_ROOT, 'frontend')
STATIC_FOLDER = os.path.join(PROJECT_ROOT, 'frontend', 'assets')

print("="*50)
print("Starting Liver Disease Prediction System")
print(f"Project Root: {PROJECT_ROOT}")
print(f"Template Folder: {TEMPLATE_FOLDER}")
print(f"Static Folder: {STATIC_FOLDER}")
print(f"Index exists: {os.path.exists(os.path.join(TEMPLATE_FOLDER, 'index.html'))}")
print("="*50)

# Initialize Flask
app = Flask(__name__, 
            template_folder=TEMPLATE_FOLDER,
            static_folder=STATIC_FOLDER,
            static_url_path='/assets')
CORS(app)

# Import utilities
from utils.preprocess import preprocess_single
from utils.feature_eng import engineer_features_enhanced, FEATURE_COLS_ENHANCED
from utils.database import init_db, save_prediction, get_history, get_record, get_trend, get_all_patient_ids
from utils.health_score import compute_health_score
from utils.early_warning import compute_early_warning
from utils.recommend import generate_recommendations
from utils.explain import get_shap_explanation, get_feature_importance
from utils.pdf_report import generate_pdf_report

# Load models
MODELS_DIR = "models"
model = None
scaler = None
feature_names = None
model_results = {}

NORMAL_RANGES = {
    "Total_Bilirubin": {"lo": 0.2, "hi": 1.2, "unit": "mg/dL"},
    "Direct_Bilirubin": {"lo": 0.0, "hi": 0.3, "unit": "mg/dL"},
    "Alkaline_Phosphatase": {"lo": 44, "hi": 147, "unit": "U/L"},
    "SGPT": {"lo": 7, "hi": 56, "unit": "U/L"},
    "SGOT": {"lo": 10, "hi": 40, "unit": "U/L"},
    "Total_Proteins": {"lo": 6.0, "hi": 8.3, "unit": "g/dL"},
    "Albumin": {"lo": 3.5, "hi": 5.0, "unit": "g/dL"},
    "AG_Ratio": {"lo": 1.0, "hi": 2.5, "unit": ""},
}


def load_models():
    global model, scaler, feature_names, model_results
    try:
        model_path = os.path.join(PROJECT_ROOT, MODELS_DIR, "lgbm_model.pkl")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print("✅ Loaded LightGBM model")
        else:
            print(f"⚠️ No model found. Run training first.")
            return False
        
        scaler_path = os.path.join(PROJECT_ROOT, MODELS_DIR, "scaler.pkl")
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            print("✅ Loaded scaler")
        
        features_path = os.path.join(PROJECT_ROOT, MODELS_DIR, "feature_names.pkl")
        if os.path.exists(features_path):
            feature_names = joblib.load(features_path)
            print(f"✅ Loaded {len(feature_names)} features")
        
        results_path = os.path.join(PROJECT_ROOT, MODELS_DIR, "model_results.json")
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                model_results = json.load(f)
        
        return True
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return False


def compute_abnormal_values(features):
    abnormal = []
    for key, ranges in NORMAL_RANGES.items():
        val = features.get(key)
        if val is None:
            continue
        val = float(val)
        if val < ranges["lo"]:
            status = "low"
        elif val > ranges["hi"]:
            status = "high"
        else:
            status = "normal"
        abnormal.append({
            "name": key.replace("_", " "),
            "value": round(val, 2),
            "unit": ranges["unit"],
            "status": status,
            "reference": f"{ranges['lo']}-{ranges['hi']} {ranges['unit']}"
        })
    return abnormal


def compute_condition_hints(features, probability, risk_level):
    hints = []
    sgpt = float(features.get("SGPT", 0))
    sgot = float(features.get("SGOT", 0))
    tb = float(features.get("Total_Bilirubin", 0))
    db = float(features.get("Direct_Bilirubin", 0))
    alp = float(features.get("Alkaline_Phosphatase", 0))
    albumin = float(features.get("Albumin", 0))
    ag_ratio = float(features.get("AG_Ratio", 0))
    deritis = sgot / (sgpt + 0.01)
    
    if deritis > 1.5 and sgot > 40:
        hints.append({"icon": "🍺", "condition": "Alcoholic Liver Disease Pattern", "confidence": "High" if deritis > 2.0 else "Moderate", "detail": f"AST/ALT ratio of {deritis:.2f} (>1.5) suggests alcoholic etiology."})
    if tb > 2.0 and db > 0.3 and alp > 200:
        hints.append({"icon": "🟡", "condition": "Obstructive Jaundice Pattern", "confidence": "High", "detail": "Direct bilirubin elevated with raised ALP suggests biliary obstruction."})
    if albumin < 3.0 and ag_ratio < 0.8:
        hints.append({"icon": "⚠️", "condition": "Chronic Liver Disease / Cirrhosis", "confidence": "High", "detail": "Low albumin and low A/G ratio indicate reduced synthetic function."})
    if sgpt > 200 or sgot > 200:
        hints.append({"icon": "🚨", "condition": "Acute Liver Injury", "confidence": "High", "detail": "Marked transaminase elevation suggests acute hepatocyte damage."})
    return hints[:4]


# ========== PAGE ROUTES ==========
# IMPORTANT: Added both / and /index.html routes

@app.route('/')
@app.route('/index.html')
def index():
    return render_template('index.html')

@app.route('/predict.html')
def predict_page():
    return render_template('predict.html')

@app.route('/insights.html')
def insights_page():
    return render_template('insights.html')

@app.route('/visualization.html')
def visualization_page():
    return render_template('visualization.html')

@app.route('/early-warning.html')
def early_warning_page():
    return render_template('early-warning.html')

@app.route('/recommendations.html')
def recommendations_page():
    return render_template('recommendations.html')

@app.route('/history.html')
def history_page():
    return render_template('history.html')

@app.route('/report.html')
def report_page():
    return render_template('report.html')

@app.route('/models.html')
def models_page():
    return render_template('models.html')

@app.route('/result.html')
def result_page():
    return render_template('result.html')


# ========== API ROUTES ==========

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "timestamp": datetime.now().isoformat()})

@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run training first."}), 503
    try:
        data = request.json
        patient_data = {
            'Age': float(data.get('Age', 0)),
            'Gender': data.get('Gender', 'Male'),
            'Total_Bilirubin': float(data.get('Total_Bilirubin', 0)),
            'Direct_Bilirubin': float(data.get('Direct_Bilirubin', 0)),
            'Alkaline_Phosphatase': float(data.get('Alkaline_Phosphatase', 0)),
            'SGPT': float(data.get('SGPT', 0)),
            'SGOT': float(data.get('SGOT', 0)),
            'Total_Proteins': float(data.get('Total_Proteins', 0)),
            'Albumin': float(data.get('Albumin', 0)),
            'AG_Ratio': float(data.get('AG_Ratio', 0))
        }
        patient_id = data.get('patient_id', 'unknown')
        
        processed = preprocess_single(patient_data)
        df_input = pd.DataFrame([processed])
        df_engineered = engineer_features_enhanced(df_input)
        X_input = df_engineered[feature_names].values
        X_scaled = scaler.transform(X_input)
        
        probability = model.predict_proba(X_scaled)[0][1] * 100
        prediction = 1 if probability >= 50 else 0
        risk_level = "High" if probability >= 70 else ("Medium" if probability >= 40 else "Low")
        
        health_score_data = compute_health_score(patient_data, probability)
        early_warning = compute_early_warning(patient_data, probability)
        recommendations = generate_recommendations(patient_data, risk_level)
        shap_top = get_shap_explanation(model, X_scaled, feature_names)
        abnormal_values = compute_abnormal_values(patient_data)
        condition_hints = compute_condition_hints(patient_data, probability, risk_level)
        
        record_id = save_prediction(
            patient_id=patient_id, age=patient_data['Age'], gender=patient_data['Gender'],
            probability=probability, risk_level=risk_level, prediction=prediction,
            features=patient_data, shap_top=shap_top, health_score=health_score_data['score']
        )
        
        return jsonify({
            "record_id": record_id, "probability": round(probability, 2), "risk_level": risk_level,
            "prediction": prediction, "health_score": health_score_data, "early_warning": early_warning,
            "recommendations": recommendations, "shap_top": shap_top[:10] if shap_top else [],
            "abnormal_values": abnormal_values, "condition_hints": condition_hints,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/history', methods=['GET'])
def history_api():
    limit = request.args.get('limit', 100, type=int)
    patient_id = request.args.get('patient_id')
    return jsonify(get_history(limit, patient_id))

@app.route('/api/history/<int:record_id>', methods=['GET'])
def get_record_api(record_id):
    record = get_record(record_id)
    if record:
        record['abnormal_values'] = compute_abnormal_values(record['features'])
        record['condition_hints'] = compute_condition_hints(record['features'], record['probability'], record['risk_level'])
        return jsonify(record)
    return jsonify({"error": "Record not found"}), 404

@app.route('/api/trend/<patient_id>', methods=['GET'])
def trend_api(patient_id):
    return jsonify(get_trend(patient_id) if patient_id != 'unknown' else [])

@app.route('/api/patients', methods=['GET'])
def patients_api():
    return jsonify(get_all_patient_ids())

@app.route('/api/models', methods=['GET'])
def models_api():
    return jsonify(model_results if model_results else {"LightGBM": {"accuracy": 0.80}})

@app.route('/api/feature-importance', methods=['GET'])
def feature_importance_api():
    try:
        return jsonify(get_feature_importance(model, feature_names) if model else [])
    except:
        return jsonify([])

@app.route('/api/report/<int:record_id>', methods=['GET'])
def download_report(record_id):
    record = get_record(record_id)
    if record:
        pdf_bytes = generate_pdf_report(record)
        return send_file(io.BytesIO(pdf_bytes), mimetype='application/pdf', as_attachment=True, download_name=f"liver_report_{record_id}.pdf")
    return jsonify({"error": "Record not found"}), 404




# ========== START SERVER ==========
if __name__ == '__main__':
    # Initialize
    init_db()
    load_models()
    
    print("\n" + "="*50)
    print("✅ Server Ready!")
    print("   Open http://localhost:5000")
    print("   Or http://localhost:5000/index.html")
    print("="*50 + "\n")
    
    app.run(debug=True, port=5000, host="0.0.0.0")

