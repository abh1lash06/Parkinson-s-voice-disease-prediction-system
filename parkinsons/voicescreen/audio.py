"""Audio conversion, validation, normalization, and 33-feature extraction."""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000

ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".ogg",
    ".webm",
    ".m4a",
    ".mp4",
    ".flac",
    ".aac",
    ".opus",
}

FEATURE_NAMES: List[str] = (
    [f"mfcc_mean_{i}" for i in range(1, 14)]
    + [f"mfcc_std_{i}" for i in range(1, 14)]
    + [
        "pitch_mean",
        "pitch_std",
        "jitter",
        "shimmer",
        "hnr",
        "voiced_fraction",
        "speech_mode",
    ]
)


class AudioValidationError(Exception):
    """Raised when uploaded or recorded audio fails validation (HTTP 422)."""

    def __init__(self, message: str, code: str = "invalid_audio") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class AudioAnalysisResult:
    features: Dict[str, float]
    feature_vector: List[float]
    raw_duration_sec: float
    trimmed_duration_sec: float
    rms_dbfs: float


def validate_extension(filename: str) -> str:
    ext = os.path.splitext((filename or "").strip().lower())[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio file type '{ext or 'unknown'}'. "
            f"Please upload WAV, MP3, OGG, WEBM, M4A, or FLAC audio.",
            code="wrong_type",
        )
    return ext


def convert_to_mono_16k_wav(input_path: str, output_wav_path: str) -> None:
    """Convert any supported audio file to mono 16 kHz PCM WAV using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-acodec",
        "pcm_s16le",
        output_wav_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not os.path.exists(output_wav_path):
        raise AudioValidationError(
            "Could not decode audio file. Please ensure it is a valid, uncorrupted audio recording.",
            code="wrong_type",
        )


def _trim_silence(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Trim leading/trailing silence and remove long internal silent gaps."""
    # Trim edges at -35 dB below peak
    trimmed, _ = librosa.effects.trim(y, top_db=35, frame_length=512, hop_length=128)
    if len(trimmed) == 0:
        return trimmed
    # Split non-silent intervals to remove long dead air
    intervals = librosa.effects.split(trimmed, top_db=35, frame_length=512, hop_length=128)
    if len(intervals) == 0:
        return np.array([], dtype=np.float32)
    chunks = [trimmed[start:end] for start, end in intervals]
    return np.concatenate(chunks)


def _extract_pitch_jitter_shimmer_hnr(
    y: np.ndarray, sr: int = TARGET_SR
) -> Tuple[float, float, float, float, float, float]:
    """Compute pitch mean/sd, jitter, shimmer, HNR, and voiced fraction."""
    frame_length = 1024
    hop_length = 256

    f0 = librosa.yin(
        y,
        fmin=65.0,
        fmax=400.0,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    # Spectral/energy voicing check alongside pitch bounds
    rms_frames = librosa.feature.rms(
        y=y, frame_length=frame_length, hop_length=hop_length
    )[0]
    rms_thresh = max(1e-4, float(np.max(rms_frames)) * 0.08)

    n_frames = min(len(f0), len(rms_frames))
    f0 = f0[:n_frames]
    rms_frames = rms_frames[:n_frames]

    voiced_mask = (
        np.isfinite(f0)
        & (f0 >= 70.0)
        & (f0 <= 380.0)
        & (rms_frames >= rms_thresh)
    )
    voiced_fraction = float(np.mean(voiced_mask)) if n_frames > 0 else 0.0
    voiced_f0 = f0[voiced_mask]

    if len(voiced_f0) >= 3:
        pitch_mean = float(np.mean(voiced_f0))
        pitch_std = float(np.std(voiced_f0))
        periods = 1.0 / voiced_f0
        mean_period = float(np.mean(periods))
        if mean_period > 0:
            jitter = float(np.mean(np.abs(np.diff(periods))) / mean_period)
        else:
            jitter = 0.0
    elif len(voiced_f0) >= 1:
        pitch_mean = float(np.mean(voiced_f0))
        pitch_std = 0.0
        jitter = 0.0
    else:
        pitch_mean = 0.0
        pitch_std = 0.0
        jitter = 0.0

    # Shimmer from frame-to-frame RMS amplitude perturbation on voiced frames
    voiced_amp = rms_frames[voiced_mask] if np.any(voiced_mask) else rms_frames
    if len(voiced_amp) >= 2 and np.mean(voiced_amp) > 0:
        shimmer = float(np.mean(np.abs(np.diff(voiced_amp))) / np.mean(voiced_amp))
    else:
        shimmer = 0.0

    # HNR via normalized autocorrelation peak on voiced frames
    hnr_values: List[float] = []
    min_lag = int(sr / 400.0)
    max_lag = int(sr / 65.0)
    for idx in range(n_frames):
        if not voiced_mask[idx]:
            continue
        start = idx * hop_length
        end = start + frame_length
        if end > len(y):
            break
        frame = y[start:end]
        frame = frame - np.mean(frame)
        energy = float(np.dot(frame, frame))
        if energy <= 1e-10:
            continue
        ac = np.correlate(frame, frame, mode="full")[len(frame) - 1 :] / energy
        if max_lag < len(ac):
            r_max = float(np.max(ac[min_lag : max_lag + 1]))
            r_max = min(max(r_max, 1e-4), 0.9999)
            hnr_values.append(10.0 * np.log10(r_max / (1.0 - r_max)))

    hnr = float(np.mean(hnr_values)) if hnr_values else 0.0

    return pitch_mean, pitch_std, jitter, shimmer, hnr, voiced_fraction


def extract_features_from_wav(
    wav_path: str, speech_mode: int, validate: bool = True
) -> AudioAnalysisResult:
    """Load 16k mono WAV, validate, remove silence, normalize, and extract 33 features."""
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    raw_duration = float(len(y) / sr)
    if validate and raw_duration < 1.0:
        raise AudioValidationError(
            f"Recording is too short ({raw_duration:.1f}s). Please record at least 1.5 seconds of clear voice.",
            code="too_short",
        )

    peak_raw = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    rms_raw = float(np.sqrt(np.mean(y**2))) if len(y) > 0 else 0.0
    rms_dbfs = float(20.0 * np.log10(max(rms_raw, 1e-9)))

    if validate:
        if peak_raw < 5e-4 or rms_raw < 1e-4:
            raise AudioValidationError(
                "Recording appears to be silent. Please check your microphone and try again.",
                code="silent",
            )
        if rms_raw < 0.0025:
            raise AudioValidationError(
                "Recording is too quiet. Please move closer to your microphone and speak clearly.",
                code="too_quiet",
            )

    y_trimmed = _trim_silence(y, sr=sr)
    trimmed_duration = float(len(y_trimmed) / sr)

    if validate and trimmed_duration < 0.8:
        raise AudioValidationError(
            f"Too little voiced audio detected ({trimmed_duration:.1f}s after removing silence). "
            "Please speak steadily for at least 2–5 seconds.",
            code="too_short",
        )

    if len(y_trimmed) == 0:
        y_trimmed = y
        trimmed_duration = raw_duration

    # Amplitude normalization (peak normalize to 0.95)
    peak = float(np.max(np.abs(y_trimmed)))
    if peak > 0:
        y_norm = (y_trimmed / peak) * 0.95
    else:
        y_norm = y_trimmed

    # 13 MFCCs -> 13 means + 13 stds
    mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=13, n_fft=512, hop_length=160)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds = np.std(mfcc, axis=1)

    pitch_mean, pitch_std, jitter, shimmer, hnr, voiced_fraction = (
        _extract_pitch_jitter_shimmer_hnr(y_norm, sr=sr)
    )

    features: Dict[str, float] = {}
    for idx in range(13):
        features[f"mfcc_mean_{idx + 1}"] = float(mfcc_means[idx])
    for idx in range(13):
        features[f"mfcc_std_{idx + 1}"] = float(mfcc_stds[idx])
    features["pitch_mean"] = pitch_mean
    features["pitch_std"] = pitch_std
    features["jitter"] = jitter
    features["shimmer"] = shimmer
    features["hnr"] = hnr
    features["voiced_fraction"] = voiced_fraction
    features["speech_mode"] = float(int(speech_mode))

    vector = [features[name] for name in FEATURE_NAMES]
    return AudioAnalysisResult(
        features=features,
        feature_vector=vector,
        raw_duration_sec=raw_duration,
        trimmed_duration_sec=trimmed_duration,
        rms_dbfs=rms_dbfs,
    )


def process_uploaded_audio(
    file_bytes: bytes,
    original_filename: str,
    speech_mode: int,
) -> AudioAnalysisResult:
    """Convert raw upload/recording to 16k mono WAV, extract features, and delete temp files."""
    ext = validate_extension(original_filename)
    if not file_bytes or len(file_bytes) < 64:
        raise AudioValidationError(
            "Uploaded audio file is empty.",
            code="too_short",
        )
    uid = uuid.uuid4().hex
    tmp_dir = tempfile.gettempdir()
    raw_path = os.path.join(tmp_dir, f"vs_raw_{uid}{ext}")
    wav_path = os.path.join(tmp_dir, f"vs_wav_{uid}.wav")

    try:
        with open(raw_path, "wb") as f:
            f.write(file_bytes)
        convert_to_mono_16k_wav(raw_path, wav_path)
        return extract_features_from_wav(wav_path, speech_mode=speech_mode, validate=True)
    finally:
        for p in (raw_path, wav_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
