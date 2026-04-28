"""
utils/recommend.py
Generates personalized clinical recommendations from patient feature values.
"""

import numpy as np


# Reference ranges (pre-log-transform values)
RANGES = {
    "Total_Bilirubin":      {"low": 0.2, "high": 1.2,  "unit": "mg/dL"},
    "Direct_Bilirubin":     {"low": 0.0, "high": 0.3,  "unit": "mg/dL"},
    "Alkaline_Phosphatase": {"low": 44,  "high": 147,  "unit": "U/L"},
    "SGPT":                 {"low": 7,   "high": 56,   "unit": "U/L"},
    "SGOT":                 {"low": 10,  "high": 40,   "unit": "U/L"},
    "Total_Proteins":       {"low": 6.0, "high": 8.3,  "unit": "g/dL"},
    "Albumin":              {"low": 3.5, "high": 5.0,  "unit": "g/dL"},
    "AG_Ratio":             {"low": 1.0, "high": 2.5,  "unit": "ratio"},
}

TIPS = {
    "Total_Bilirubin_high": {
        "icon": "🟡",
        "msg":  "Elevated Total Bilirubin detected. This may indicate liver dysfunction or bile duct obstruction. Consult a hepatologist.",
        "action": "Schedule liver function test within 2 weeks."
    },
    "Direct_Bilirubin_high": {
        "icon": "🟠",
        "msg":  "High Direct Bilirubin may suggest obstructive jaundice or hepatocellular damage.",
        "action": "Ultrasound of the abdomen is recommended."
    },
    "Alkaline_Phosphatase_high": {
        "icon": "⚠️",
        "msg":  "Elevated Alkaline Phosphatase may indicate bile duct or bone disease.",
        "action": "Avoid alcohol; discuss medication review with your doctor."
    },
    "SGPT_high": {
        "icon": "🔴",
        "msg":  "High SGPT (ALT) is a strong marker of liver cell damage. This is one of the most important liver enzymes.",
        "action": "Avoid alcohol, fatty foods, and hepatotoxic drugs. Lifestyle changes recommended urgently."
    },
    "SGOT_high": {
        "icon": "🔴",
        "msg":  "High SGOT (AST) can indicate liver or heart muscle damage.",
        "action": "Repeat bloodwork in 4–6 weeks; avoid strenuous exercise before testing."
    },
    "Albumin_low": {
        "icon": "💛",
        "msg":  "Low Albumin indicates reduced liver protein synthesis — a sign of chronic liver disease.",
        "action": "Increase protein intake; consider nutritional counseling."
    },
    "Total_Proteins_low": {
        "icon": "🥗",
        "msg":  "Low Total Proteins may reflect malnutrition or chronic liver disease.",
        "action": "Dietary protein increase advised; consider dietitian referral."
    },
    "AG_Ratio_low": {
        "icon": "🩺",
        "msg":  "Low A/G Ratio can indicate liver disease, kidney disease, or immune disorders.",
        "action": "Further blood tests including immunoglobulin panel suggested."
    },
}

LIFESTYLE_TIPS = [
    "🥦 Maintain a plant-rich, low-fat diet with minimal processed food.",
    "🚫 Avoid alcohol entirely or limit to < 1 unit/day.",
    "💧 Stay well-hydrated (8–10 glasses of water daily).",
    "🏃 30 minutes of moderate exercise, 5 days a week.",
    "💊 Avoid over-the-counter NSAIDs/paracetamol without medical guidance.",
    "🧘 Manage stress — chronic stress elevates liver enzymes.",
    "📅 Schedule follow-up liver function tests every 3 months.",
]


def generate_recommendations(raw_values: dict, risk_level: str) -> dict:
    """
    Generate personalized recommendations.
    raw_values: original (pre-log) patient values.
    risk_level: 'Low', 'Medium', or 'High'
    Returns: {alerts: [...], lifestyle: [...], urgency: str}
    """
    alerts = []

    for col, ref in RANGES.items():
        val = raw_values.get(col)
        if val is None:
            continue
        val = float(val)

        if col in ["Albumin", "Total_Proteins", "AG_Ratio"]:
            if val < ref["low"]:
                key = f"{col}_low"
                if key in TIPS:
                    alerts.append({**TIPS[key], "feature": col,
                                   "value": val, "reference": f">{ref['low']} {ref['unit']}"})
        else:
            if val > ref["high"]:
                key = f"{col}_high"
                if key in TIPS:
                    alerts.append({**TIPS[key], "feature": col,
                                   "value": val, "reference": f"<{ref['high']} {ref['unit']}"})

    urgency_map = {
        "Low":    "✅ Routine monitoring recommended.",
        "Medium": "⚠️ Please consult a doctor within 2–4 weeks.",
        "High":   "🚨 Immediate medical consultation required. Do not delay."
    }

    return {
        "alerts":    alerts,
        "lifestyle": LIFESTYLE_TIPS if risk_level in ("Medium", "High") else LIFESTYLE_TIPS[:3],
        "urgency":   urgency_map.get(risk_level, "Consult your doctor.")
    }
