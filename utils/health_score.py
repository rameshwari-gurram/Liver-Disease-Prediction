"""utils/health_score.py — Liver Health Score (0–100)"""

def compute_health_score(raw: dict, prob_pct: float) -> dict:
    """
    Composite Liver Health Score (higher = healthier).
    Score = 100 minus weighted penalty from probability + biomarker deviations.
    """
    base = 100 - prob_pct  # start from inverse of risk

    # Biomarker penalties
    penalties = []
    CHECKS = [
        ("SGPT",                 0,  56,  10),
        ("SGOT",                 0,  40,  10),
        ("Total_Bilirubin",      0,  1.2,  8),
        ("Direct_Bilirubin",     0,  0.3,  7),
        ("Alkaline_Phosphatase", 0,  147,  6),
        ("Albumin",              3.5, 99,  6),   # low albumin is bad
        ("Total_Proteins",       6.0, 99,  5),
        ("AG_Ratio",             1.0, 99,  4),
    ]
    for key, lo, hi, weight in CHECKS:
        val = raw.get(key)
        if val is None: continue
        val = float(val)
        if val > hi:
            excess = min((val - hi) / max(hi, 1) * 100, 100)
            penalties.append(excess * weight / 100)
        elif val < lo:
            deficit = min((lo - val) / max(lo, 1) * 100, 100)
            penalties.append(deficit * weight / 100)

    total_penalty = sum(penalties)
    score = max(0, min(100, base - total_penalty * 0.3))
    score = round(score, 1)

    if score >= 75:   grade, label, color = "A", "Excellent", "#22c55e"
    elif score >= 55: grade, label, color = "B", "Good",      "#84cc16"
    elif score >= 40: grade, label, color = "C", "Fair",      "#f59e0b"
    elif score >= 25: grade, label, color = "D", "Poor",      "#f97316"
    else:             grade, label, color = "F", "Critical",  "#ef4444"

    return {"score": round(score, 1), "grade": grade,
            "label": label, "color": color, "max": 100}
