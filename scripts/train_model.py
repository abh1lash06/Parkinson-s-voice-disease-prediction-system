"""Train the VoiceScreen RandomForestClassifier on IPVS + Figshare datasets.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --reuse-features
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from voicescreen.audio import FEATURE_NAMES, TARGET_SR, convert_to_mono_16k_wav, extract_features_from_wav

DATA_DIR = ROOT_DIR / "data"
RAW_IPVS_DIR = DATA_DIR / "raw" / "ipvs" / "italian_parkinson"
RAW_FIGSHARE_DIR = DATA_DIR / "raw" / "figshare"
MODELS_DIR = ROOT_DIR / "models"
SAMPLE_DIR = ROOT_DIR / "sample_audio"

FEATURES_CSV = MODELS_DIR / "features.csv"
MODEL_PATH = MODELS_DIR / "voicescreen_rf.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def _collect_audio_records() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    # 1. IPVS (VA1, VA2 = vowel; B1, B2 = reading)
    if RAW_IPVS_DIR.exists():
        for wav_path in sorted(RAW_IPVS_DIR.rglob("*.wav")):
            fname = wav_path.name.upper()
            if fname.startswith(("VA1", "VA2")):
                task_type = "vowel"
                speech_mode = 0
            elif fname.startswith(("B1", "B2")):
                task_type = "reading"
                speech_mode = 1
            else:
                continue

            cohort_dir = wav_path.parent.parent.name
            participant_name = wav_path.parent.name
            # Cohorts: 15 Young Healthy Control, 22 Elderly Healthy Control -> label 0
            #          1-5, 6-10, 11-16, 17-28 (or parent '28 People with Parkinson's disease') -> label 1
            path_str = str(wav_path).lower()
            is_control = "healthy control" in path_str
            label = 0 if is_control else 1
            cohort = "IPVS_HC" if is_control else "IPVS_PD"
            participant_id = f"IPVS_{cohort_dir}_{participant_name}".replace(" ", "_")

            records.append(
                {
                    "source": "IPVS",
                    "cohort": cohort,
                    "participant_id": participant_id,
                    "label": label,
                    "task_type": task_type,
                    "speech_mode": speech_mode,
                    "wav_path": str(wav_path),
                }
            )

    # 2. Figshare (PD_AH -> label 1, HC_AH -> label 0; all sustained vowel /a/)
    if RAW_FIGSHARE_DIR.exists():
        for wav_path in sorted(RAW_FIGSHARE_DIR.rglob("*.wav")):
            path_upper = str(wav_path).upper()
            if "PD_AH" in path_upper:
                label = 1
                cohort = "FIG_PD"
            elif "HC_AH" in path_upper:
                label = 0
                cohort = "FIG_HC"
            else:
                continue

            participant_id = f"FIG_{wav_path.stem}"
            records.append(
                {
                    "source": "Figshare",
                    "cohort": cohort,
                    "participant_id": participant_id,
                    "label": label,
                    "task_type": "vowel",
                    "speech_mode": 0,
                    "wav_path": str(wav_path),
                }
            )

    return records


def _extract_dataset_features(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    chunk_sec = 7.0
    min_chunk_sec = 2.0

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, rec in enumerate(records, start=1):
            if idx % 40 == 0 or idx == len(records):
                print(f"[features] Processing file {idx}/{len(records)} ...")
            tmp_wav = os.path.join(tmpdir, f"conv_{idx}.wav")
            try:
                convert_to_mono_16k_wav(rec["wav_path"], tmp_wav)
                y, sr = sf.read(tmp_wav, dtype="float32")
            except Exception as exc:
                print(f"[warn] Skipping {rec['wav_path']}: {exc}")
                continue

            duration = len(y) / sr
            # Segment long reading passages (>10s) into ~7s chunks so they match live/upload window
            if rec["task_type"] == "reading" and duration > 10.0:
                chunk_samples = int(chunk_sec * sr)
                min_samples = int(min_chunk_sec * sr)
                segments = []
                for start in range(0, len(y), chunk_samples):
                    seg = y[start : start + chunk_samples]
                    if len(seg) >= min_samples:
                        segments.append(seg)
            else:
                segments = [y]

            for seg_idx, seg in enumerate(segments):
                seg_wav = os.path.join(tmpdir, f"seg_{idx}_{seg_idx}.wav")
                sf.write(seg_wav, seg, sr)
                try:
                    res = extract_features_from_wav(
                        seg_wav, speech_mode=rec["speech_mode"], validate=False
                    )
                except Exception:
                    continue

                row: Dict[str, Any] = {
                    "example_id": f"{rec['participant_id']}__{Path(rec['wav_path']).stem}__c{seg_idx}",
                    "participant_id": rec["participant_id"],
                    "source": rec["source"],
                    "cohort": rec["cohort"],
                    "task_type": rec["task_type"],
                    "label": rec["label"],
                    "wav_path": rec["wav_path"],
                    "raw_duration_sec": round(res.raw_duration_sec, 3),
                }
                row.update(res.features)
                rows.append(row)

    df = pd.DataFrame(rows)
    return df


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    return {
        "n_examples": int(len(y_true)),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    max_depth=None,
                    min_samples_leaf=1,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _export_sample_clips(
    holdout_df: pd.DataFrame, holdout_probs: np.ndarray
) -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    df_h = holdout_df.copy()
    df_h["prob"] = holdout_probs

    selections = [
        ("sample_vowel_high.wav", (df_h["task_type"] == "vowel") & (df_h["label"] == 1), False),
        ("sample_vowel_low.wav", (df_h["task_type"] == "vowel") & (df_h["label"] == 0), True),
        ("sample_reading_high.wav", (df_h["task_type"] == "reading") & (df_h["label"] == 1), False),
        ("sample_reading_low.wav", (df_h["task_type"] == "reading") & (df_h["label"] == 0), True),
    ]

    for out_name, mask, ascending in selections:
        sub = df_h[mask].sort_values("prob", ascending=ascending)
        if sub.empty:
            continue
        chosen = sub.iloc[0]
        src_wav = chosen["wav_path"]
        out_path = SAMPLE_DIR / out_name
        # Export a clean 16k mono WAV (clipped to <=9s for reading so it's crisp)
        convert_to_mono_16k_wav(src_wav, str(out_path))
        y, sr = sf.read(str(out_path), dtype="float32")
        if len(y) > sr * 9:
            sf.write(str(out_path), y[: sr * 9], sr)
        print(
            f"[samples] Saved {out_name} (participant={chosen['participant_id']}, "
            f"prob={chosen['prob']*100:.1f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoiceScreen RandomForest model.")
    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help="Reuse existing models/features.csv instead of re-extracting audio features.",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.reuse_features and FEATURES_CSV.exists():
        print(f"[train] Reusing extracted features from {FEATURES_CSV}")
        df = pd.read_csv(FEATURES_CSV)
    else:
        records = _collect_audio_records()
        if not records:
            raise RuntimeError(
                "No dataset files found. Run `python scripts/download_data.py` first."
            )
        print(f"[train] Found {len(records)} source WAV files across IPVS & Figshare.")
        df = _extract_dataset_features(records)
        df.to_csv(FEATURES_CSV, index=False)
        print(f"[train] Saved {len(df)} feature rows to {FEATURES_CSV}")

    # Participant-independent stratified split
    part_meta = (
        df.groupby("participant_id")
        .agg(cohort=("cohort", "first"), label=("label", "first"))
        .reset_index()
    )
    part_meta["stratum"] = part_meta["cohort"]

    train_parts, holdout_parts = train_test_split(
        part_meta["participant_id"],
        test_size=0.25,
        random_state=42,
        stratify=part_meta["stratum"],
    )
    train_set = set(train_parts)
    holdout_set = set(holdout_parts)

    train_df = df[df["participant_id"].isin(train_set)].reset_index(drop=True)
    holdout_df = df[df["participant_id"].isin(holdout_set)].reset_index(drop=True)

    X_train = train_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_train = train_df["label"].to_numpy(dtype=int)
    groups_train = train_df["participant_id"].to_numpy()

    X_holdout = holdout_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_holdout = holdout_df["label"].to_numpy(dtype=int)

    # 4-fold grouped CV on training set
    sgkf = StratifiedGroupKFold(n_splits=4)
    cv_aucs, cv_accs, cv_sens, cv_specs, cv_f1s = [], [], [], [], []
    for tr_idx, va_idx in sgkf.split(X_train, y_train, groups_train):
        fold_pipe = _build_pipeline()
        fold_pipe.fit(X_train[tr_idx], y_train[tr_idx])
        va_prob = fold_pipe.predict_proba(X_train[va_idx])[:, 1]
        m = _compute_metrics(y_train[va_idx], va_prob)
        if m["roc_auc"] is not None:
            cv_aucs.append(m["roc_auc"])
        cv_accs.append(m["accuracy"])
        cv_sens.append(m["sensitivity"])
        cv_specs.append(m["specificity"])
        cv_f1s.append(m["f1"])

    # Fit final model on all training data
    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)

    holdout_probs = pipeline.predict_proba(X_holdout)[:, 1]
    overall_m = _compute_metrics(y_holdout, holdout_probs)

    vowel_mask = (holdout_df["task_type"] == "vowel").to_numpy()
    read_mask = (holdout_df["task_type"] == "reading").to_numpy()
    vowel_m = _compute_metrics(y_holdout[vowel_mask], holdout_probs[vowel_mask])
    read_m = _compute_metrics(y_holdout[read_mask], holdout_probs[read_mask])

    rf = pipeline.named_steps["classifier"]
    importances = sorted(
        [
            {"feature": name, "importance": round(float(imp), 5)}
            for name, imp in zip(FEATURE_NAMES, rf.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    metrics_payload = {
        "dataset": {
            "total_participants": int(df["participant_id"].nunique()),
            "total_examples": int(len(df)),
            "train_participants": int(train_df["participant_id"].nunique()),
            "train_examples": int(len(train_df)),
            "holdout_participants": int(holdout_df["participant_id"].nunique()),
            "holdout_examples": int(len(holdout_df)),
            "holdout_vowel_examples": int(np.sum(vowel_mask)),
            "holdout_reading_examples": int(np.sum(read_mask)),
        },
        "holdout": {
            "overall": overall_m,
            "vowel": vowel_m,
            "reading": read_m,
        },
        "cv_4fold": {
            "n_examples": int(len(train_df)),
            "roc_auc_mean": round(float(np.mean(cv_aucs)), 4) if cv_aucs else None,
            "accuracy_mean": round(float(np.mean(cv_accs)), 4),
            "sensitivity_mean": round(float(np.mean(cv_sens)), 4),
            "specificity_mean": round(float(np.mean(cv_specs)), 4),
            "f1_mean": round(float(np.mean(cv_f1s)), 4),
        },
        "top_features": importances[:15],
    }

    joblib.dump({"pipeline": pipeline, "feature_names": FEATURE_NAMES}, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    _export_sample_clips(holdout_df, holdout_probs)

    print("\n=== VoiceScreen Training Summary ===")
    print(f"Participants: {metrics_payload['dataset']['total_participants']} "
          f"(Train={metrics_payload['dataset']['train_participants']}, "
          f"Holdout={metrics_payload['dataset']['holdout_participants']})")
    print(f"Examples:     {metrics_payload['dataset']['total_examples']} "
          f"(Train={metrics_payload['dataset']['train_examples']}, "
          f"Holdout={metrics_payload['dataset']['holdout_examples']})")
    print(f"Holdout Overall -> AUC={overall_m['roc_auc']}, Acc={overall_m['accuracy']}, "
          f"Sens={overall_m['sensitivity']}, Spec={overall_m['specificity']}, F1={overall_m['f1']}")
    print(f"Holdout Vowel   -> N={vowel_m['n_examples']}, AUC={vowel_m['roc_auc']}, Acc={vowel_m['accuracy']}")
    print(f"Holdout Reading -> N={read_m['n_examples']}, AUC={read_m['roc_auc']}, Acc={read_m['accuracy']}")
    print(f"4-Fold Group CV -> AUC={metrics_payload['cv_4fold']['roc_auc_mean']}, "
          f"Acc={metrics_payload['cv_4fold']['accuracy_mean']}")


if __name__ == "__main__":
    main()
