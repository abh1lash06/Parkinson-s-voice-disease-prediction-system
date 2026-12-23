"""Two-page ReportLab PDF report generator for VoiceScreen."""

from __future__ import annotations

import io
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from voicescreen.ml import get_feature_display_rows, load_model_metrics

BRAND_NAVY = colors.HexColor("#0F2942")
BRAND_TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#475569")

RISK_COLORS = {
    "Low": colors.HexColor("#15803D"),
    "Moderate": colors.HexColor("#B45309"),
    "High": colors.HexColor("#B91C1C"),
}

RISK_BG = {
    "Low": colors.HexColor("#DCFCE7"),
    "Moderate": colors.HexColor("#FEF3C7"),
    "High": colors.HexColor("#FEE2E2"),
}


def generate_pdf_report(
    result: Dict[str, Any], user: Dict[str, Any]
) -> bytes:
    """Build a two-page ReportLab PDF for a screening result."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"VoiceScreen Report {result.get('result_code', '')}",
        author="VoiceScreen Screening Prototype",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "VS_H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=BRAND_NAVY,
        spaceAfter=4,
    )
    h2 = ParagraphStyle(
        "VS_H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=BRAND_NAVY,
        spaceBefore=10,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "VS_Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=TEXT_DARK,
    )
    muted = ParagraphStyle(
        "VS_Muted",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=TEXT_MUTED,
    )
    big_metric = ParagraphStyle(
        "VS_BigMetric",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=BRAND_NAVY,
    )
    disclaimer_style = ParagraphStyle(
        "VS_Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#7F1D1D"),
    )

    story = []
    avail_width = letter[0] - 1.3 * inch  # ~7.2 inches

    # ================= PAGE 1 =================
    header_table = Table(
        [
            [
                Paragraph("<b>VoiceScreen</b> — Voice Screening Estimate Report", h1),
                Paragraph(
                    f"<b>Report ID:</b> {result.get('result_code', 'N/A')}<br/>"
                    f"<b>Date:</b> {result.get('created_at', '')}",
                    muted,
                ),
            ]
        ],
        colWidths=[avail_width * 0.65, avail_width * 0.35],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, 0), 1.5, BRAND_TEAL),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 10))

    # Summary panel (3 wide columns so percentages fit cleanly without wrapping/clipping)
    risk_band = result.get("risk_band", "Moderate")
    risk_color = RISK_COLORS.get(risk_band, BRAND_NAVY)
    risk_bg = RISK_BG.get(risk_band, LIGHT_BG)

    likelihood_str = f"{float(result.get('likelihood_pct', 0.0)):.1f}%"
    confidence_str = f"{float(result.get('confidence_pct', 0.0)):.1f}%"

    risk_style = ParagraphStyle(
        "VS_Risk",
        parent=big_metric,
        textColor=risk_color,
    )

    summary_table = Table(
        [
            [
                Paragraph("<b>PARKINSON'S-LIKE LIKELIHOOD</b>", muted),
                Paragraph("<b>SCREENING RISK BAND</b>", muted),
                Paragraph("<b>MODEL CONFIDENCE</b>", muted),
            ],
            [
                Paragraph(likelihood_str, big_metric),
                Paragraph(f"{risk_band} Risk", risk_style),
                Paragraph(confidence_str, big_metric),
            ],
            [
                Paragraph("Non-diagnostic probability estimate", muted),
                Paragraph("Low &lt;35% | Mod 35–64% | High ≥65%", muted),
                Paragraph("Tree agreement &amp; margin score", muted),
            ],
        ],
        colWidths=[avail_width / 3.0] * 3,
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (1, 0), (1, -1), risk_bg),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # Participant & Test Details
    story.append(Paragraph("Test &amp; Participant Details", h2))
    test_label = (
        "Sustained Vowel (/a/)"
        if result.get("test_type") == "vowel"
        else "Reading Passage"
    )
    details_data = [
        ["Participant", user.get("full_name", "N/A"), "Account Email", user.get("email", "N/A")],
        ["Test Mode", test_label, "Input Source", str(result.get("input_source", "upload")).title()],
        [
            "Raw Duration",
            f"{float(result.get('raw_duration_sec', 0.0)):.2f} s",
            "Voiced / Trimmed",
            f"{float(result.get('trimmed_duration_sec', 0.0)):.2f} s",
        ],
    ]
    if result.get("prompt_text"):
        details_data.append(
            [
                "Prompt",
                Paragraph(str(result["prompt_text"]), body),
                "Raw Audio",
                "Deleted immediately after analysis",
            ]
        )

    details_table = Table(
        details_data,
        colWidths=[
            avail_width * 0.17,
            avail_width * 0.33,
            avail_width * 0.18,
            avail_width * 0.32,
        ],
    )
    details_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_DARK),
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(details_table)
    story.append(Spacer(1, 10))

    # Measured Acoustic Features
    story.append(Paragraph("Measured Acoustic Features (Subset of 33 Extracted Features)", h2))
    feat_rows = [["Acoustic Feature", "Measured Value", "Clinical / Signal Interpretation"]]
    for row in get_feature_display_rows(result.get("features", {})):
        feat_rows.append([row["name"], row["value"], row["note"]])

    feat_table = Table(
        feat_rows,
        colWidths=[avail_width * 0.26, avail_width * 0.26, avail_width * 0.48],
    )
    feat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BRAND_NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(feat_table)
    story.append(Spacer(1, 12))

    # Page 1 Notice Box
    p1_notice = Table(
        [
            [
                Paragraph(
                    "<b>IMPORTANT NOTICE — NOT A MEDICAL DIAGNOSIS:</b> This VoiceScreen output is an "
                    "experimental acoustic screening estimate only. It does not diagnose Parkinson's disease. "
                    "If you have any health concerns, please see a qualified doctor or neurologist.",
                    disclaimer_style,
                )
            ]
        ],
        colWidths=[avail_width],
    )
    p1_notice.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#FCA5A5")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(p1_notice)

    # ================= PAGE 2 =================
    story.append(PageBreak())
    story.append(Paragraph("Model Summary &amp; Validation Metrics", h1))
    story.append(Spacer(1, 6))

    metrics = load_model_metrics()
    dataset_info = metrics.get("dataset", {})
    holdout = metrics.get("holdout", {})
    cv = metrics.get("cv_4fold", {})

    model_summary_text = (
        f"VoiceScreen uses a single <b>RandomForestClassifier</b> (500 trees, "
        f"<code>max_features='sqrt'</code>, <code>class_weight='balanced_subsample'</code>, "
        f"median imputer) trained on <b>33 acoustic features</b> extracted from 16 kHz mono WAV audio "
        f"(13 MFCC means, 13 MFCC standard deviations, pitch mean &amp; SD, jitter, shimmer, HNR, "
        f"voiced fraction, and speech-mode flag).<br/><br/>"
        f"<b>Training &amp; Holdout Cohort:</b> {dataset_info.get('total_participants', 142)} participants "
        f"({dataset_info.get('total_examples', 676)} recordings) from two CC BY 4.0 datasets: "
        f"IPVS (Italian Parkinson's Voice and Speech) and Figshare sustained-vowel recordings. "
        f"Evaluation uses a strict participant-independent split "
        f"({dataset_info.get('train_participants', 106)} train / "
        f"{dataset_info.get('holdout_participants', 36)} held-out participants)."
    )
    story.append(Paragraph(model_summary_text, body))
    story.append(Spacer(1, 10))

    def _fmt_pct(val: Any) -> str:
        if val is None:
            return "N/A"
        return f"{float(val) * 100.0:.1f}%"

    def _fmt_num(val: Any) -> str:
        if val is None:
            return "N/A"
        return f"{float(val):.3f}"

    overall = holdout.get("overall", {})
    vowel_m = holdout.get("vowel", {})
    read_m = holdout.get("reading", {})
    cm = overall.get("confusion_matrix", [[0, 0], [0, 0]])

    metrics_rows = [
        ["Evaluation Split", "Examples (N)", "ROC-AUC", "Accuracy", "Sensitivity", "Specificity", "F1 Score"],
        [
            "Held-Out Overall",
            str(overall.get("n_examples", 160)),
            _fmt_num(overall.get("roc_auc")),
            _fmt_pct(overall.get("accuracy")),
            _fmt_pct(overall.get("sensitivity")),
            _fmt_pct(overall.get("specificity")),
            _fmt_num(overall.get("f1")),
        ],
        [
            "Held-Out Vowel (/a/)",
            str(vowel_m.get("n_examples", 44)),
            _fmt_num(vowel_m.get("roc_auc")),
            _fmt_pct(vowel_m.get("accuracy")),
            _fmt_pct(vowel_m.get("sensitivity")),
            _fmt_pct(vowel_m.get("specificity")),
            _fmt_num(vowel_m.get("f1")),
        ],
        [
            "Held-Out Reading",
            str(read_m.get("n_examples", 116)),
            _fmt_num(read_m.get("roc_auc")),
            _fmt_pct(read_m.get("accuracy")),
            _fmt_pct(read_m.get("sensitivity")),
            _fmt_pct(read_m.get("specificity")),
            _fmt_num(read_m.get("f1")),
        ],
        [
            "Train 4-Fold Group CV",
            str(cv.get("n_examples", 516)),
            _fmt_num(cv.get("roc_auc_mean")),
            _fmt_pct(cv.get("accuracy_mean")),
            _fmt_pct(cv.get("sensitivity_mean")),
            _fmt_pct(cv.get("specificity_mean")),
            _fmt_num(cv.get("f1_mean")),
        ],
    ]

    metrics_table = Table(
        metrics_rows,
        colWidths=[
            avail_width * 0.24,
            avail_width * 0.12,
            avail_width * 0.12,
            avail_width * 0.13,
            avail_width * 0.13,
            avail_width * 0.13,
            avail_width * 0.13,
        ],
    )
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BRAND_NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )

    cm_text = Paragraph(
        f"<b>Held-Out Confusion Matrix (Threshold 50%):</b> "
        f"True Negatives = {cm[0][0]}, False Positives = {cm[0][1]}, "
        f"False Negatives = {cm[1][0]}, True Positives = {cm[1][1]}.",
        muted,
    )

    # Keep metrics section whole on Page 2
    story.append(
        KeepTogether(
            [
                Paragraph("Real Holdout &amp; Cross-Validation Performance", h2),
                metrics_table,
                Spacer(1, 6),
                cm_text,
            ]
        )
    )
    story.append(Spacer(1, 14))

    # Full Medical Disclaimer
    disclaimer_block = KeepTogether(
        [
            Paragraph("Full Medical &amp; Research Disclaimer", h2),
            Table(
                [
                    [
                        Paragraph(
                            "<b>1. Non-Diagnostic Prototype:</b> VoiceScreen is an academic and research "
                            "prototype. It is NOT cleared, approved, or intended for clinical diagnosis, "
                            "treatment, or medical decision-making.<br/><br/>"
                            "<b>2. Acoustic Confounders:</b> Voice acoustics (pitch, jitter, shimmer, HNR, "
                            "and spectral envelope) can be affected by common non-neurological factors such as "
                            "colds, vocal fatigue, dehydration, allergies, background noise, or microphone "
                            "hardware differences.<br/><br/>"
                            "<b>3. Dataset Scope &amp; Limitations:</b> Training data combines Italian read/vowel "
                            "recordings (IPVS) and telephone sustained-vowel recordings (Figshare). Differences "
                            "in language, age, or consumer microphone acoustics may affect screening estimates.<br/><br/>"
                            "<b>4. Recommended Action:</b> Regardless of whether your screening estimate is Low, "
                            "Moderate, or High, <b>this is not a diagnosis — see a doctor</b> or qualified "
                            "neurologist if you are experiencing persistent voice changes or motor symptoms.",
                            disclaimer_style,
                        )
                    ]
                ],
                colWidths=[avail_width],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#FCA5A5")),
                        ("TOPPADDING", (0, 0), (-1, -1), 9),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ]
                ),
            ),
        ]
    )
    story.append(disclaimer_block)

    doc.build(story)
    return buf.getvalue()
