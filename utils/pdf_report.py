"""utils/pdf_report.py — ReportLab PDF report generation."""

import json
from datetime import datetime
from io import BytesIO

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                  Table, TableStyle, HRFlowable, KeepTogether)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


BRAND   = colors.HexColor("#1e40af")
ACCENT  = colors.HexColor("#3b82f6")
LOW_C   = colors.HexColor("#16a34a")
MED_C   = colors.HexColor("#d97706")
HIGH_C  = colors.HexColor("#dc2626")
LIGHT   = colors.HexColor("#eff6ff")
GRAY    = colors.HexColor("#6b7280")
LGRAY   = colors.HexColor("#f3f4f6")

RISK_COLOR = {"Low": LOW_C, "Medium": MED_C, "High": HIGH_C}
NORMAL_RANGES = {
    "Total_Bilirubin":      (0.2, 1.2,  "mg/dL"),
    "Direct_Bilirubin":     (0.0, 0.3,  "mg/dL"),
    "Alkaline_Phosphatase": (44,  147,  "U/L"),
    "SGPT":                 (7,   56,   "U/L"),
    "SGOT":                 (10,  40,   "U/L"),
    "Total_Proteins":       (6.0, 8.3,  "g/dL"),
    "Albumin":              (3.5, 5.0,  "g/dL"),
    "AG_Ratio":             (1.0, 2.5,  ""),
}


def _styles():
    s = getSampleStyleSheet()
    base = {"fontName": "Helvetica", "leading": 14}
    return {
        "title":    ParagraphStyle("title",    fontSize=22, textColor=BRAND,
                                   alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", fontSize=11, textColor=GRAY,
                                   alignment=TA_CENTER, fontName="Helvetica", spaceAfter=12),
        "h2":       ParagraphStyle("h2",       fontSize=13, textColor=BRAND,
                                   fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=6),
        "body":     ParagraphStyle("body",     fontSize=10, textColor=colors.black,
                                   fontName="Helvetica", leading=15, spaceAfter=4),
        "small":    ParagraphStyle("small",    fontSize=9,  textColor=GRAY,
                                   fontName="Helvetica", leading=13),
        "bold":     ParagraphStyle("bold",     fontSize=10, fontName="Helvetica-Bold",
                                   textColor=colors.black, spaceAfter=4),
        "risk_low":  ParagraphStyle("rlow",  fontSize=18, textColor=LOW_C,
                                    fontName="Helvetica-Bold", alignment=TA_CENTER),
        "risk_med":  ParagraphStyle("rmed",  fontSize=18, textColor=MED_C,
                                    fontName="Helvetica-Bold", alignment=TA_CENTER),
        "risk_high": ParagraphStyle("rhigh", fontSize=18, textColor=HIGH_C,
                                    fontName="Helvetica-Bold", alignment=TA_CENTER),
    }


def generate_pdf_report(record: dict) -> bytes:
    buf  = BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=letter,
                              leftMargin=0.75*inch, rightMargin=0.75*inch,
                              topMargin=0.75*inch, bottomMargin=0.75*inch)
    st   = _styles()
    W    = 7.0 * inch   # content width
    story = []

    features = record.get("features", {}) if isinstance(record.get("features"), dict) else {}
    shap_top  = record.get("shap_top", [])  if isinstance(record.get("shap_top"), list) else []
    rl        = record.get("risk_level", "Unknown")
    prob      = record.get("probability", 0)
    pred      = record.get("prediction", 0)
    score     = record.get("health_score", 0)
    ts        = record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    pid       = record.get("patient_id", "—")
    rid       = record.get("id", "—")

    # ── Header ──────────────────────────────────────────────────────
    story.append(Paragraph("🫀 Liver Disease Risk Report", st["title"]))
    story.append(Paragraph(f"Generated on {ts}  •  Report ID: #{rid}", st["subtitle"]))
    story.append(HRFlowable(width=W, thickness=2, color=BRAND))
    story.append(Spacer(1, 10))

    # ── Patient Info ─────────────────────────────────────────────────
    story.append(Paragraph("Patient Information", st["h2"]))
    pdata = [
        ["Patient ID", pid,     "Age",    features.get("Age", "—")],
        ["Gender",    features.get("Gender","—"), "Date", ts[:10]],
    ]
    pt = Table(pdata, colWidths=[1.2*inch, 2.0*inch, 1.2*inch, 2.0*inch])
    pt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), LIGHT),
        ("BACKGROUND", (2,0), (2,-1), LIGHT),
        ("FONTNAME",   (0,0), (-1,-1), "Helvetica"),
        ("FONTNAME",   (0,0), (0,-1),  "Helvetica-Bold"),
        ("FONTNAME",   (2,0), (2,-1),  "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 10),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [colors.white, LGRAY]),
        ("PADDING",    (0,0), (-1,-1), 6),
    ]))
    story.append(pt)
    story.append(Spacer(1, 12))

    # ── Prediction Result ─────────────────────────────────────────────
    story.append(Paragraph("Prediction Result", st["h2"]))
    rc    = RISK_COLOR.get(rl, GRAY)
    rdata = [
        ["Risk Level", "Probability", "Outcome", "Health Score"],
        [rl, f"{prob:.1f}%", "Disease" if pred==1 else "Healthy", f"{score}/100"],
    ]
    rt = Table(rdata, colWidths=[W/4]*4)
    rt.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0),  BRAND),
        ("TEXTCOLOR",   (0,0), (-1,0),  colors.white),
        ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 11),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("ROWHEIGHT",   (0,1), (-1,1),  28),
        ("BACKGROUND",  (0,1), (0,1),   colors.HexColor("#fef3c7") if rl=="Medium"
                                        else (colors.HexColor("#fee2e2") if rl=="High"
                                              else colors.HexColor("#dcfce7"))),
        ("TEXTCOLOR",   (0,1), (0,1),   rc),
        ("FONTNAME",    (0,1), (0,1),   "Helvetica-Bold"),
        ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#d1d5db")),
        ("PADDING",     (0,0), (-1,-1), 8),
    ]))
    story.append(rt)
    story.append(Spacer(1, 6))

    # Risk message
    msg_map = {
        "Low":    "Low probability of liver disease. Maintain current healthy habits and retest annually.",
        "Medium": "Moderate risk detected. Consult a physician within 2–4 weeks for further evaluation.",
        "High":   "High risk of liver disease. Seek immediate medical evaluation. Do not delay.",
    }
    story.append(Paragraph(f"<b>Clinical Note:</b> {msg_map.get(rl,'')}", st["body"]))
    story.append(Spacer(1, 12))

    # ── Biomarker Values ──────────────────────────────────────────────
    story.append(Paragraph("Biomarker Values vs Normal Range", st["h2"]))
    bhead = [["Biomarker", "Your Value", "Normal Range", "Status"]]
    brows = []
    for key, (lo, hi, unit) in NORMAL_RANGES.items():
        val = features.get(key)
        if val is None: continue
        val = float(val)
        status = "Normal"
        sc = colors.HexColor("#dcfce7")
        tc = LOW_C
        if val < lo:   status="Low";  sc=colors.HexColor("#fef9c3"); tc=MED_C
        elif val > hi: status="High"; sc=colors.HexColor("#fee2e2"); tc=HIGH_C
        brows.append([key.replace("_"," "),
                      f"{val} {unit}",
                      f"{lo}–{hi} {unit}",
                      status])
    bt = Table(bhead + brows, colWidths=[2.0*inch, 1.5*inch, 2.0*inch, 1.2*inch])
    bt_style = [
        ("BACKGROUND",  (0,0), (-1,0),  BRAND),
        ("TEXTCOLOR",   (0,0), (-1,0),  colors.white),
        ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTNAME",    (0,1), (0,-1),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0,1),(-1,-1), [colors.white, LGRAY]),
        ("PADDING",     (0,0), (-1,-1), 6),
        ("ALIGN",       (1,0), (-1,-1), "CENTER"),
    ]
    for i, row in enumerate(brows):
        status_val = row[3]
        color_map = {"High": colors.HexColor("#fee2e2"),
                     "Low":  colors.HexColor("#fef9c3"),
                     "Normal": colors.HexColor("#dcfce7")}
        bt_style.append(("BACKGROUND", (3,i+1),(3,i+1), color_map.get(status_val, colors.white)))
    bt.setStyle(TableStyle(bt_style))
    story.append(bt)
    story.append(Spacer(1, 12))

    # ── SHAP Explainability ───────────────────────────────────────────
    if shap_top:
        story.append(Paragraph("AI Explainability — Key Factors (SHAP)", st["h2"]))
        story.append(Paragraph(
            "The following features had the greatest influence on this prediction. "
            "Positive SHAP values increase disease risk; negative values reduce it.",
            st["body"]))
        story.append(Spacer(1, 6))
        shead = [["Feature", "SHAP Value", "Direction"]]
        srows = []
        for s in shap_top[:8]:
            direction = "↑ Increases Risk" if s.get("shap_value", 0) > 0 else "↓ Reduces Risk"
            srows.append([s.get("feature","—"), f"{s.get('shap_value',0):.4f}", direction])
        st2 = Table(shead+srows, colWidths=[2.5*inch, 1.5*inch, 2.7*inch])
        st2.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0),  ACCENT),
            ("TEXTCOLOR",   (0,0), (-1,0),  colors.white),
            ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
            ("FONTSIZE",    (0,0), (-1,-1), 9),
            ("GRID",        (0,0), (-1,-1), 0.5, colors.HexColor("#d1d5db")),
            ("ROWBACKGROUNDS", (0,1),(-1,-1), [colors.white, LGRAY]),
            ("PADDING",     (0,0), (-1,-1), 6),
        ]))
        story.append(st2)
        story.append(Spacer(1, 12))

    # ── Recommendations ───────────────────────────────────────────────
    story.append(Paragraph("Personalized Recommendations", st["h2"]))
    story.append(Paragraph(
        "Based on your prediction and biomarker profile:", st["body"]))
    lifestyle_tips = [
        "Maintain a plant-rich, low-fat diet. Minimize processed foods and added sugars.",
        "Avoid or strictly limit alcohol — even moderate consumption stresses the liver.",
        "Drink 8–10 glasses of water daily to support liver detoxification.",
        "Exercise at moderate intensity for at least 30 minutes, 5 days per week.",
        "Avoid over-the-counter NSAIDs and paracetamol without medical guidance.",
        "Schedule follow-up liver function tests every 3–6 months.",
        "Report any jaundice (yellowing of skin/eyes), dark urine, or fatigue to your doctor.",
    ]
    for tip in lifestyle_tips:
        story.append(Paragraph(f"• {tip}", st["body"]))
    story.append(Spacer(1, 12))

    # ── Disclaimer ────────────────────────────────────────────────────
    story.append(HRFlowable(width=W, thickness=1, color=GRAY))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "⚠️ DISCLAIMER: This report is generated by an AI-based system for informational "
        "purposes only. It does NOT constitute a medical diagnosis. Always consult a "
        "qualified healthcare professional for medical advice and treatment decisions.",
        st["small"]))

    doc.build(story)
    return buf.getvalue()
