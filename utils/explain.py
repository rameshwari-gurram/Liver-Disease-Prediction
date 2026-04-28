"""
utils/explain.py
SHAP-based explainability for single predictions and global feature importance.
"""

import numpy as np
import joblib
import shap


def get_shap_explanation(model, X_input, feature_names):
    """
    Compute SHAP values for a single prediction.
    Returns list of {feature, value, shap_value} dicts sorted by |shap|.
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_input)

        # LightGBM tree explainer returns array of shape (n, features)
        if isinstance(shap_vals, list):
            sv = shap_vals[1][0]   # class 1 (disease)
        else:
            sv = shap_vals[0]

        contributions = []
        for i, fname in enumerate(feature_names):
            contributions.append({
                "feature":    fname,
                "raw_value":  float(X_input[0][i]),
                "shap_value": float(sv[i])
            })

        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions[:10]   # top-10

    except Exception as e:
        print(f"SHAP error: {e}")
        return []


def get_feature_importance(model, feature_names):
    """
    Global feature importance from LightGBM (gain-based).
    Returns sorted list of {feature, importance} dicts.
    """
    try:
        imp = model.feature_importances_
        fi = [{"feature": f, "importance": float(v)}
              for f, v in zip(feature_names, imp)]
        fi.sort(key=lambda x: x["importance"], reverse=True)
        return fi
    except Exception:
        return []
