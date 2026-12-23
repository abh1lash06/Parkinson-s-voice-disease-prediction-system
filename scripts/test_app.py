"""Comprehensive 27-check smoke test for VoiceScreen using a temporary SQLite DB.

Usage:
    python scripts/test_app.py
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from voicescreen.audio import extract_features_from_wav
from voicescreen.db import create_screening_result, create_user
from voicescreen.ml import predict_screening


def _make_wav_bytes(duration_sec: float, amplitude: float, freq: float = 140.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * freq * t)
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _wav_to_mp3_bytes(wav_path: Path) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-b:a", "128k", mp3_path],
            check=True,
        )
        return Path(mp3_path).read_bytes()
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)


def run_tests() -> None:
    sample_vowel = ROOT_DIR / "sample_audio" / "sample_vowel_high.wav"
    sample_reading = ROOT_DIR / "sample_audio" / "sample_reading_low.wav"
    if not sample_vowel.exists() or not sample_reading.exists():
        raise FileNotFoundError("Missing sample_audio clips. Run scripts/train_model.py first.")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_voicescreen.db")
        app = create_app({"TESTING": True, "DATABASE": db_path})

        # Seed demo user in temp DB for check 26
        with app.app_context():
            demo_uid = create_user("demo@team13.local", "Demo User", "Demo1234!", age=60)
            v_feat = extract_features_from_wav(str(sample_vowel), speech_mode=0, validate=True)
            v_l, v_c, v_b = predict_screening(v_feat.feature_vector)
            create_screening_result(
                demo_uid, "vowel", "Sustained /a/", "sample",
                v_feat.raw_duration_sec, v_feat.trimmed_duration_sec, v_l, v_c, v_b, v_feat.features
            )

        client = app.test_client()
        passed = 0

        def check(num: int, name: str, cond: bool, detail: str = "") -> None:
            nonlocal passed
            if not cond:
                raise AssertionError(f"Check {num} FAILED ({name}): {detail}")
            passed += 1
            print(f"[PASS {num:02d}/27] {name}")

        # 1. Home page
        r = client.get("/")
        check(1, "Home page loads with disclaimer", r.status_code == 200 and b"Not a diagnosis" in r.data)

        # 2. Unauthenticated dashboard redirect
        r = client.get("/dashboard", follow_redirects=False)
        check(2, "Unauthenticated /dashboard redirects", r.status_code == 302 and "/login" in r.headers["Location"])

        # 3. Register page
        r = client.get("/register")
        check(3, "Register page loads", r.status_code == 200)

        # 4. Register User A
        r = client.post(
            "/register",
            data={"full_name": "Alice Tester", "email": "alice@example.com", "password": "Password123!", "age": "55"},
            follow_redirects=True,
        )
        check(4, "User A registration succeeds", r.status_code == 200 and b"Alice Tester" in r.data)

        # 5. Dashboard
        r = client.get("/dashboard")
        check(5, "Dashboard loads", r.status_code == 200 and b"Sustained-Vowel Test" in r.data)

        # 6. Vowel test page
        r = client.get("/test/vowel")
        check(6, "Sustained-Vowel test page loads", r.status_code == 200 and b"AAAA" in r.data)

        # 7. Reading test page
        r = client.get("/test/reading")
        check(7, "Reading test page loads", r.status_code == 200 and b"Reading Passage Test" in r.data)

        # 8. Sample list API
        r = client.get("/api/samples")
        check(8, "GET /api/samples returns sample clips", r.status_code == 200 and len(r.get_json()["samples"]) >= 2)

        # 9. Analyze built-in sample
        r = client.post("/api/analyze/sample", json={"sample_id": "vowel_high"})
        d_sample = r.get_json()
        check(9, "POST /api/analyze/sample succeeds", r.status_code == 200 and "result_id" in d_sample)
        sample_res_id = d_sample["result_id"]

        # 10. WAV vowel upload
        r = client.post(
            "/api/analyze",
            data={
                "audio": (io.BytesIO(sample_vowel.read_bytes()), "vowel_test.wav"),
                "test_type": "vowel",
                "prompt_text": "Sustained /a/",
                "input_source": "upload",
            },
            content_type="multipart/form-data",
        )
        d_wav = r.get_json()
        check(10, "WAV vowel upload succeeds", r.status_code == 200 and "result_id" in d_wav)
        wav_res_id = d_wav["result_id"]

        # 11. MP3 speech upload
        mp3_bytes = _wav_to_mp3_bytes(sample_reading)
        r = client.post(
            "/api/analyze",
            data={
                "audio": (io.BytesIO(mp3_bytes), "reading_test.mp3"),
                "test_type": "reading",
                "prompt_text": "The rainbow is a division of white light.",
                "input_source": "upload",
            },
            content_type="multipart/form-data",
        )
        d_mp3 = r.get_json()
        check(11, "MP3 speech upload succeeds", r.status_code == 200 and "result_id" in d_mp3)
        mp3_res_id = d_mp3["result_id"]

        # 12. Result page 1 (WAV)
        r = client.get(f"/results/{wav_res_id}")
        check(12, "Vowel result page loads", r.status_code == 200 and b"Screening Estimate" in r.data)

        # 13. Result page 2 (MP3)
        r = client.get(f"/results/{mp3_res_id}")
        check(13, "Reading result page loads", r.status_code == 200 and b"Reading Passage" in r.data)

        # 14. PDF 1 download
        r = client.get(f"/results/{wav_res_id}/pdf")
        check(14, "PDF 1 download valid", r.status_code == 200 and r.mimetype == "application/pdf" and r.data.startswith(b"%PDF-"))

        # 15. PDF 2 download
        r = client.get(f"/results/{mp3_res_id}/pdf")
        check(15, "PDF 2 download valid", r.status_code == 200 and r.mimetype == "application/pdf" and r.data.startswith(b"%PDF-"))

        # 16. 422 too-short
        short_wav = _make_wav_bytes(0.3, 0.5)
        r = client.post(
            "/api/analyze",
            data={"audio": (io.BytesIO(short_wav), "short.wav"), "test_type": "vowel"},
            content_type="multipart/form-data",
        )
        check(16, "422 on too-short audio", r.status_code == 422 and r.get_json()["code"] == "too_short")

        # 17. 422 too-quiet
        quiet_wav = _make_wav_bytes(2.5, 0.001)
        r = client.post(
            "/api/analyze",
            data={"audio": (io.BytesIO(quiet_wav), "quiet.wav"), "test_type": "vowel"},
            content_type="multipart/form-data",
        )
        check(17, "422 on too-quiet audio", r.status_code == 422 and r.get_json()["code"] == "too_quiet")

        # 18. 422 silent
        silent_wav = _make_wav_bytes(2.5, 0.0)
        r = client.post(
            "/api/analyze",
            data={"audio": (io.BytesIO(silent_wav), "silent.wav"), "test_type": "vowel"},
            content_type="multipart/form-data",
        )
        check(18, "422 on silent audio", r.status_code == 422 and r.get_json()["code"] == "silent")

        # 19. 422 wrong-type
        r = client.post(
            "/api/analyze",
            data={"audio": (io.BytesIO(b"not an audio file"), "notes.txt"), "test_type": "vowel"},
            content_type="multipart/form-data",
        )
        check(19, "422 on wrong file type", r.status_code == 422 and r.get_json()["code"] == "wrong_type")

        # 20. History page
        r = client.get("/history")
        check(20, "History page lists user results", r.status_code == 200 and b"Your Screening History" in r.data)

        # 21. Profile page GET
        r = client.get("/profile")
        check(21, "Profile page loads", r.status_code == 200 and b"alice@example.com" in r.data)

        # 22. Profile update POST
        r = client.post(
            "/profile",
            data={"full_name": "Alice Updated", "age": "56", "notes": "Test note", "new_password": ""},
            follow_redirects=True,
        )
        check(22, "Profile update persists", r.status_code == 200 and b"Alice Updated" in r.data)

        # 23. Delete history item
        r = client.post(f"/history/{sample_res_id}/delete", follow_redirects=True)
        check(23, "Delete history item succeeds", r.status_code == 200 and b"Screening result deleted" in r.data)

        # 24. Logout
        r = client.get("/logout", follow_redirects=True)
        check(24, "Logout succeeds", r.status_code == 200 and b"signed out" in r.data)

        # 25. User B isolation
        client.post(
            "/register",
            data={"full_name": "Bob Isolated", "email": "bob@example.com", "password": "Password123!"},
            follow_redirects=True,
        )
        r_res = client.get(f"/results/{wav_res_id}")
        r_pdf = client.get(f"/results/{wav_res_id}/pdf")
        r_del = client.post(f"/history/{wav_res_id}/delete")
        check(
            25,
            "Strict per-user isolation enforced",
            r_res.status_code == 404 and r_pdf.status_code == 404 and r_del.status_code == 404,
        )
        client.get("/logout")

        # 26. Demo user login
        r = client.post(
            "/login",
            data={"email": "demo@team13.local", "password": "Demo1234!"},
            follow_redirects=True,
        )
        check(26, "Demo login succeeds", r.status_code == 200 and b"Demo User" in r.data)

        # 27. No admin page
        r = client.get("/admin")
        check(27, "No /admin route exists", r.status_code == 404)

        print(f"\nALL {passed}/27 SMOKE TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
