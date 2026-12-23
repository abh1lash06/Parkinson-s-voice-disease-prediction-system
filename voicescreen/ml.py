"""Model loading, inference, risk band assignment, and metrics access."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np

from voicescreen.audio import FEATURE_NAMES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "voicescreen_rf.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")


def assign_risk_band(likelihood_pct: float) -> str:
    """Low (<35%), Moderate (35-64%), High (>=65%)."""
    if likelihood_pct < 35.0:
        return "Low"
    if likelihood_pct < 65.0:
        return "Moderate"
    return "High"


@lru_cache(maxsize=1)
def load_model_bundle() -> Dict[str, Any]:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run scripts/train_model.py first."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_model_metrics() -> Dict[str, Any]:
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_screening(feature_vector: List[float]) -> Tuple[float, float, str]:
    """Return (likelihood_pct, confidence_pct, risk_band) for a 33-feature vector."""
    bundle = load_model_bundle()
    pipeline = bundle["pipeline"]
    X = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
    probs = pipeline.predict_proba(X)[0]
    # Class 1 = Parkinson's-like voice pattern
    p_pd = float(probs[1])
    likelihood_pct = round(p_pd * 100.0, 1)

    # Confidence % reflects margin from decision boundary (50% -> 50% confidence, 100%/0% -> 100% confidence)
    # Also incorporates tree agreement across the RandomForest estimators
    imputer = pipeline.named_steps["imputer"]
    rf = pipeline.named_steps["classifier"]
    X_imp = imputer.transform(X)
    tree_probs = np.array([tree.predict_proba(X_imp)[0][1] for tree in rf.estimators_])
    tree_std = float(np.std(tree_probs))
    margin_conf = abs(p_pd - 0.5) * 2.0  # 0..1
    agreement_conf = max(0.0, 1.0 - 2.0 * tree_std)
    confidence_pct = round(min(99.0, max(50.0, (0.65 * margin_conf + 0.35 * agreement_conf) * 100.0)), 1)

    risk_band = assign_risk_band(likelihood_pct)
    return likelihood_pct, confidence_pct, risk_band


def get_feature_display_rows(features: Dict[str, float]) -> List[Dict[str, str]]:
    """Format key acoustic features for UI and PDF display."""
    return [
        {
            "name": "Pitch Mean (F0)",
            "value": f"{features.get('pitch_mean', 0.0):.1f} Hz",
            "note": "Average fundamental frequency",
        },
        {
            "name": "Pitch SD",
            "value": f"{features.get('pitch_std', 0.0):.1f} Hz",
            "note": "Fundamental frequency variability",
        },
        {
            "name": "Jitter (local)",
            "value": f"{features.get('jitter', 0.0) * 100.0:.2f}%",
            "note": "Cycle-to-cycle pitch perturbation",
        },
        {
            "name": "Shimmer (local)",
            "value": f"{features.get('shimmer', 0.0) * 100.0:.2f}%",
            "note": "Frame-to-frame amplitude perturbation",
        },
        {
            "name": "HNR",
            "value": f"{features.get('hnr', 0.0):.1f} dB",
            "note": "Harmonics-to-Noise Ratio",
        },
        {
            "name": "Voiced Fraction",
            "value": f"{features.get('voiced_fraction', 0.0) * 100.0:.1f}%",
            "note": "Proportion of voiced speech frames",
        },
        {
            "name": "MFCC 1–4 Means",
            "value": ", ".join(
                f"{features.get(f'mfcc_mean_{i}', 0.0):.1f}" for i in range(1, 5)
            ),
            "note": "Spectral envelope coefficients (13 total extracted)",
        },
        {
            "name": "Speech Mode Flag",
            "value": "Reading (1)" if int(features.get("speech_mode", 0)) == 1 else "Sustained Vowel (0)",
            "note": "Task indicator passed to Random Forest",
        },
    ]
