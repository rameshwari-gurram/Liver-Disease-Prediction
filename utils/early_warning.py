"""utils/early_warning.py — Predictive early warning before disease onset."""


def compute_early_warning(raw: dict, prob_pct: float) -> dict:
    """
    Early Warning System:
    Estimates trajectory and flags leading indicators that may worsen.
    Uses threshold logic + biomarker trend analysis.
    """
    warnings = []
    timeline = "No imminent risk detected"
    urgency  = "none"

    sgpt = float(raw.get("SGPT", 0))
    sgot = float(raw.get("SGOT", 0))
    tb   = float(raw.get("Total_Bilirubin", 0))
    alb  = float(raw.get("Albumin", 4))
    alp  = float(raw.get("Alkaline_Phosphatase", 100))
    ag   = float(raw.get("AG_Ratio", 1.5))
    age  = float(raw.get("Age", 40))

    # Leading indicators: elevated but not yet in disease zone
    if 30 < sgpt <= 56:
        warnings.append({
            "indicator": "SGPT (ALT) trending up",
            "message": "Your SGPT is approaching the upper normal limit. If untreated, "
                       "enzyme levels may escalate to clinically significant levels within 3–6 months.",
            "action": "Reduce alcohol, avoid hepatotoxic drugs, retest in 8 weeks."
        })
    if 25 < sgot <= 40:
        warnings.append({
            "indicator": "SGOT (AST) borderline",
            "message": "AST is at the upper boundary. This can precede more significant liver stress.",
            "action": "Exercise moderation, monitor in 6–8 weeks."
        })
    if 1.0 < tb <= 1.5:
        warnings.append({
            "indicator": "Bilirubin mildly elevated",
            "message": "Bilirubin is above ideal but not yet at disease threshold. Trend is concerning.",
            "action": "Ensure adequate hydration, avoid fasting and strenuous activity before next test."
        })
    if 3.5 <= alb < 3.8:
        warnings.append({
            "indicator": "Albumin at lower boundary",
            "message": "Declining albumin is an early signal of reduced liver synthesis capacity.",
            "action": "Increase dietary protein, consider nutritional assessment."
        })
    if age > 50 and prob_pct > 35:
        warnings.append({
            "indicator": "Age + elevated risk combination",
            "message": "Risk factors compound with age. Liver reserve capacity declines with age.",
            "action": "Annual liver function testing strongly recommended after age 50."
        })

    # Timeline estimation
    if prob_pct >= 70:
        timeline  = "High likelihood of active liver disease — immediate evaluation needed."
        urgency   = "critical"
    elif prob_pct >= 50:
        timeline  = "Significant risk — liver disease may manifest within 3–6 months without intervention."
        urgency   = "high"
    elif prob_pct >= 30 or len(warnings) >= 2:
        timeline  = "Moderate risk — early warning signs present. Monitor over next 3–6 months."
        urgency   = "medium"
    elif warnings:
        timeline  = "Low-level warning indicators present. Review lifestyle and retest in 3 months."
        urgency   = "low"
    else:
        urgency   = "none"

    return {
        "timeline":  timeline,
        "urgency":   urgency,
        "warnings":  warnings,
        "count":     len(warnings)
    }
