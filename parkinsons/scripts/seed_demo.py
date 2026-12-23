"""Seed the demo account (demo@team13.local / Demo1234!) with two held-out sample results.

Usage:
    python scripts/seed_demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from voicescreen.audio import extract_features_from_wav
from voicescreen.db import (
    create_screening_result,
    create_user,
    get_db,
    get_user_by_email,
    list_results_for_user,
)
from voicescreen.ml import predict_screening

DEMO_EMAIL = "demo@team13.local"
DEMO_PASS = "Demo1234!"
DEMO_NAME = "Demo Participant"


def main() -> None:
    app = create_app()
    sample_dir = ROOT_DIR / "sample_audio"
    vowel_sample = sample_dir / "sample_vowel_high.wav"
    reading_sample = sample_dir / "sample_reading_low.wav"

    if not vowel_sample.exists() or not reading_sample.exists():
        raise FileNotFoundError(
            "Sample audio clips not found in sample_audio/. Run scripts/train_model.py first."
        )

    with app.app_context():
        user = get_user_by_email(DEMO_EMAIL)
        if not user:
            uid = create_user(
                email=DEMO_EMAIL,
                full_name=DEMO_NAME,
                password=DEMO_PASS,
                age=62,
                notes="Seeded demo account using held-out validation clips.",
            )
        else:
            uid = user["id"]

        existing = list_results_for_user(uid)
        if existing:
            print(f"[seed_demo] Demo user already has {len(existing)} result(s). Skipping duplicate seed.")
            return

        # Seed 1: Vowel High risk (VS-000001 if fresh DB)
        v_res = extract_features_from_wav(str(vowel_sample), speech_mode=0, validate=True)
        v_like, v_conf, v_band = predict_screening(v_res.feature_vector)
        r1 = create_screening_result(
            user_id=uid,
            test_type="vowel",
            prompt_text="Sustained /a/ vowel (5-10 seconds)",
            input_source="sample",
            raw_duration_sec=v_res.raw_duration_sec,
            trimmed_duration_sec=v_res.trimmed_duration_sec,
            likelihood_pct=v_like,
            confidence_pct=v_conf,
            risk_band=v_band,
            features=v_res.features,
        )

        # Seed 2: Reading Low risk (VS-000002 if fresh DB)
        s_res = extract_features_from_wav(str(reading_sample), speech_mode=1, validate=True)
        s_like, s_conf, s_band = predict_screening(s_res.feature_vector)
        r2 = create_screening_result(
            user_id=uid,
            test_type="reading",
            prompt_text="The rainbow is a division of white light into many beautiful colors.",
            input_source="sample",
            raw_duration_sec=s_res.raw_duration_sec,
            trimmed_duration_sec=s_res.trimmed_duration_sec,
            likelihood_pct=s_like,
            confidence_pct=s_conf,
            risk_band=s_band,
            features=s_res.features,
        )

        print(f"[seed_demo] Seeded {DEMO_EMAIL} / {DEMO_PASS}")
        print(f"  1) {r1['result_code']} (vowel): {r1['likelihood_pct']}% [{r1['risk_band']}]")
        print(f"  2) {r2['result_code']} (reading): {r2['likelihood_pct']}% [{r2['risk_band']}]")


if __name__ == "__main__":
    main()
