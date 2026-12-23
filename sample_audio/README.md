# VoiceScreen Sample Audio Clips

These clips are exported from the **held-out evaluation split** (never seen during Random Forest training) by `scripts/train_model.py` so the web UI (`/test/vowel`, `/test/reading`) and `scripts/test_app.py` can run end-to-end verification out of the box.

| Filename | Task Mode | Cohort Source | Expected Screening Band |
| :--- | :--- | :--- | :--- |
| `sample_vowel_high.wav` | Sustained `/a/` vowel | IPVS PD held-out participant | High Risk |
| `sample_vowel_low.wav` | Sustained `/a/` vowel | Figshare HC held-out participant | Low Risk |
| `sample_reading_high.wav` | Read passage | IPVS PD held-out participant | High Risk |
| `sample_reading_low.wav` | Read passage | IPVS HC held-out participant | Low Risk |

All files are converted to mono 16 kHz PCM WAV.
