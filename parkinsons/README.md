# VoiceScreen — Voice-Based Parkinson’s Screening Estimate Prototype

> **Medical Disclaimer — Not a Diagnosis:** VoiceScreen is an academic and research prototype. It is **not** a medical device and does **not** diagnose, treat, or rule out Parkinson’s disease. Always consult a qualified physician or neurologist for medical advice.

VoiceScreen is a full-stack Flask + SQLite + `scikit-learn` + `ffmpeg` + ReportLab web application that analyzes brief voice recordings (sustained `/a/` vowel or read speech) using **33 acoustic features** and a single `RandomForestClassifier` to produce a non-diagnostic Parkinson’s-like likelihood estimate and a two-page PDF report.

---

## Quick Start (Out-of-the-Box)

The repository includes the pre-trained model (`models/voicescreen_rf.joblib`), holdout metrics (`models/model_metrics.json`), and held-out sample clips (`sample_audio/`), so the app runs immediately without retraining:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:3000** in your browser.

### Demo Account
If you run `python scripts/seed_demo.py`, a demo account is created with two real held-out sample results (`VS-000001` vowel High risk, `VS-000002` reading Low risk):
- **Email:** `demo@team13.local`
- **Password:** `Demo1234!`

---

## Application Features & Architecture

- **Pages (No Admin Page):**
  - `/` — Landing page with clear non-diagnostic disclaimer.
  - `/register`, `/login`, `/logout` — Werkzeug password hashing, Flask session management, strict per-user data isolation.
  - `/dashboard` — Compact recent-results list (responsive on 1280px desktop and 390px mobile) with quick links to both tests.
  - `/test/vowel` — Sustained-Vowel Test (hold `"AAAA"` for 5–10s, auto-stop at 10s).
  - `/test/reading` — Reading Test (read displayed English sentence aloud, up to 10s).
  - `/results/<id>` — Screening estimate, Parkinson’s-like likelihood %, model confidence %, risk band (`Low <35%`, `Moderate 35–64%`, `High ≥65%`), test details, and measured acoustic features.
  - `/results/<id>/pdf` — Two-page ReportLab PDF (Page 1: summary panel, test details, acoustic features; Page 2: model summary, real holdout metrics table, full medical disclaimer).
  - `/history` — Per-user saved results with delete, view, and PDF download.
  - `/profile` — View and update user profile info and password.
- **Audio Pipeline (`voicescreen/audio.py`):**
  1. Accepts `MediaRecorder` live browser stream (with live timer, progress bar, and real-time input level meter), file upload (WAV, MP3, OGG, WEBM, M4A, FLAC), or built-in sample clips (`/api/analyze/sample`).
  2. Converts audio via `ffmpeg` to mono 16 kHz PCM WAV.
  3. Applies silence trimming and peak amplitude normalization.
  4. Validates audio and returns clear `422` JSON errors for `too_short`, `too_quiet`, `silent`, or `wrong_type` files.
  5. Extracts **33 acoustic features**: 13 MFCC means, 13 MFCC standard deviations, pitch mean & SD, local jitter, local shimmer, HNR (Harmonics-to-Noise Ratio), voiced fraction, and speech-mode flag (`0` = vowel, `1` = reading).
  6. Deletes raw audio files immediately after feature extraction.

---

## Datasets & Why Certain Corpora Were Skipped

### Included Public Datasets (CC BY 4.0)
1. **IPVS (Italian Parkinson’s Voice and Speech, Dimauro & Girardi 2019)** via Hugging Face (`birgermoell/Italian_Parkinsons_Voice_and_Speech`) — 223 `VA1`/`VA2` sustained `/a/` and `B1`/`B2` read-text WAV files across PD, Elderly Healthy Control, and Young Healthy Control cohorts.
2. **Figshare Sustained-Vowel Set (Prior et al. 2023, `doi:10.6084/m9.figshare.23849127`)** — 81 telephone-channel sustained `/a/` recordings (PD and Healthy Control).

### Figshare Subset Limitations
- The Figshare corpus consists of **telephone-bandpass sustained `/a/` vowels** (narrower frequency response and codec artifacts compared to studio/laptop microphones) and contains **no connected-speech/reading passages**.
- Consequently, sustained-vowel cross-cohort performance is lower than read-speech performance, and telephone vs. consumer-mic domain shift remains a known limitation.

### Why Restricted Datasets Were Skipped
- **PC-GITA, MDVR-KCL, and NeuroVoz** were excluded from automated training because they require institutional Data Use Agreements (DUAs), manual researcher approval, or gated access that cannot be reproducibly fetched via public unauthenticated scripts.

---

## Model & Real Holdout Metrics

- **Model:** Single `scikit-learn` `RandomForestClassifier` (`n_estimators=500`, `max_features="sqrt"`, `class_weight="balanced_subsample"`, `max_depth=None`, `min_samples_leaf=1`, median `SimpleImputer`, `random_state=42`).
- **Split:** Participant-independent, stratified by cohort (`109` train participants / `1,035` examples; `37` held-out participants / `397` examples: `45` vowel, `352` reading; long reading passages segmented into ~7s chunks).

| Split | Examples (N) | ROC-AUC | Accuracy | Sensitivity | Specificity | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Held-Out Overall** | 397 | 0.9880 | 93.2% | 89.4% | 97.0% | 0.9291 |
| **Held-Out Vowel (/a/)** | 45 | 0.7728 | 68.9% | 66.7% | 71.4% | 0.6957 |
| **Held-Out Reading** | 352 | 0.9967 | 96.3% | 92.5% | 100.0% | 0.9612 |
| **4-Fold Group CV (Train)** | 1,035 | 0.9921 | 94.2% | 96.3% | 91.8% | 0.9461 |

---

## Scripts & Verification

- `python scripts/download_data.py` — Downloads IPVS (HF) and Figshare (`23849127`) raw audio.
- `python scripts/train_model.py` (or `--reuse-features`) — Extracts 33 features, trains the Random Forest, saves `models/voicescreen_rf.joblib`, `models/model_metrics.json`, `models/features.csv`, and exports held-out clips to `sample_audio/`.
- `python scripts/seed_demo.py` — Seeds `demo@team13.local` / `Demo1234!`.
- `python scripts/test_app.py` — Runs the 27-check smoke test against a temporary SQLite database.
