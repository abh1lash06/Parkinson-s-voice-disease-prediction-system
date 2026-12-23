"""Audio conversion, validation, normalization, and 33-feature extraction."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import resample_poly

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


def _frame_rms(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Compute per-frame RMS energy using pure NumPy."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))
    n_frames = 1 + (len(y) - frame_length) // hop_length
    strides = (y.strides[0] * hop_length, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_frames, frame_length), strides=strides)
    return np.sqrt(np.mean(frames * frames, axis=1))


def _trim_silence(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Trim leading/trailing silence and remove long internal silent gaps."""
    frame_length, hop_length = 512, 128
    rms = _frame_rms(y, frame_length, hop_length)
    if len(rms) == 0 or np.max(rms) <= 0:
        return np.array([], dtype=np.float32)
    # -35 dB below peak
    thresh = np.max(rms) * (10.0 ** (-35.0 / 20.0))
    active = rms >= thresh
    if not np.any(active):
        return np.array([], dtype=np.float32)
    chunks = []
    in_chunk = False
    start = 0
    for i, flag in enumerate(active):
        if flag and not in_chunk:
            start = i * hop_length
            in_chunk = True
        elif not flag and in_chunk:
            end = min(len(y), i * hop_length + frame_length)
            chunks.append(y[start:end])
            in_chunk = False
    if in_chunk:
        chunks.append(y[start:])
    return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)


def _yin_f0(
    y: np.ndarray,
    fmin: float = 65.0,
    fmax: float = 400.0,
    sr: int = TARGET_SR,
    frame_length: int = 1024,
    hop_length: int = 256,
    trough_threshold: float = 0.1,
) -> np.ndarray:
    """Fast vectorized pure-NumPy YIN pitch estimator (avoids numba JIT issues)."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))

    # Frame the signal into (n_frames, frame_length)
    n_frames = 1 + (len(y) - frame_length) // hop_length
    strides = (y.strides[0] * hop_length, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_frames, frame_length), strides=strides)

    min_period = max(2, int(np.floor(sr / fmax)))
    max_period = min(frame_length // 2, int(np.ceil(sr / fmin)))
    if max_period <= min_period:
        return np.full(n_frames, fmin, dtype=np.float64)

    # Difference function via FFT autocorrelation
    fft_len = 1 << (2 * frame_length - 1).bit_length()
    F = np.fft.rfft(frames, n=fft_len, axis=1)
    acf = np.fft.irfft(F * np.conj(F), n=fft_len, axis=1)[:, : max_period + 1]

    # Cumulative energy terms for d(tau) = E1 + E2 - 2*acf(tau)
    sq = frames * frames
    csum = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(sq, axis=1)], axis=1)
    e1 = csum[:, frame_length - np.arange(max_period + 1)]
    e2 = csum[:, frame_length:] - csum[:, : max_period + 1]
    # Align: for lag tau, sum_{j=0}^{W-1-tau} (x[j] - x[j+tau])^2
    # Using W = frame_length // 2 for standard YIN window
    W = frame_length // 2
    e1_w = csum[:, W : W + 1]  # energy of first W samples
    e2_w = csum[:, W : W + max_period + 1] - csum[:, : max_period + 1]
    # Recompute acf over W samples: pad frames[:, :W] and frames
    F1 = np.fft.rfft(frames[:, :W], n=fft_len, axis=1)
    F2 = np.fft.rfft(frames, n=fft_len, axis=1)
    acf_w = np.fft.irfft(np.conj(F1) * F2, n=fft_len, axis=1)[:, : max_period + 1]
    diff = np.maximum(0.0, e1_w + e2_w - 2.0 * acf_w)

    # Cumulative mean normalized difference function (CMNDF)
    cmndf = np.ones_like(diff)
    taus = np.arange(1, max_period + 1, dtype=np.float64)
    cum_diff = np.cumsum(diff[:, 1:], axis=1)
    denom = np.where(cum_diff > 1e-12, cum_diff, 1e-12)
    cmndf[:, 1:] = diff[:, 1:] * taus / denom

    # Pick first local minimum below trough_threshold in [min_period, max_period]
    sub = cmndf[:, min_period : max_period + 1]
    f0 = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        row = sub[i]
        # Find local minima
        below = np.where(row < trough_threshold)[0]
        if len(below) > 0:
            idx = below[0]
            while idx + 1 < len(row) and row[idx + 1] < row[idx]:
                idx += 1
        else:
            idx = int(np.argmin(row))

        tau = min_period + idx
        # Parabolic interpolation around tau
        if 0 < idx < len(row) - 1:
            s0, s1, s2 = row[idx - 1], row[idx], row[idx + 1]
            d = 2.0 * (s0 - 2.0 * s1 + s2)
            if abs(d) > 1e-12:
                tau = tau + np.clip((s0 - s2) / d, -0.5, 0.5)
        f0[i] = sr / max(tau, 1e-6)
    return f0


def _extract_pitch_jitter_shimmer_hnr(
    y: np.ndarray, sr: int = TARGET_SR
) -> Tuple[float, float, float, float, float, float]:
    """Compute pitch mean/sd, jitter, shimmer, HNR, and voiced fraction."""
    frame_length = 1024
    hop_length = 256

    f0 = _yin_f0(
        y,
        fmin=65.0,
        fmax=400.0,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    # Spectral/energy voicing check alongside pitch bounds
    rms_frames = _frame_rms(y, frame_length=frame_length, hop_length=hop_length)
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
        g = math.gcd(TARGET_SR, sr)
        y = resample_poly(y, TARGET_SR // g, sr // g).astype(np.float32)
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

    # 13 MFCCs -> 13 means + 13 stds (pure NumPy/SciPy, no librosa/numba)
    n_fft, hop_length, n_mels, n_mfcc = 512, 160, 40, 13
    y_f = np.asarray(y_norm, dtype=np.float64)
    if len(y_f) < n_fft:
        y_f = np.pad(y_f, (0, n_fft - len(y_f)))
    n_frames = 1 + (len(y_f) - n_fft) // hop_length
    strides = (y_f.strides[0] * hop_length, y_f.strides[0])
    frames = np.lib.stride_tricks.as_strided(y_f, shape=(n_frames, n_fft), strides=strides)
    window = np.hanning(n_fft)
    power_spec = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2

    low_mel = 0.0
    high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            fb[m - 1, f_left:f_center] = (np.arange(f_left, f_center) - f_left) / (f_center - f_left)
        if f_right > f_center:
            fb[m - 1, f_center:f_right] = (f_right - np.arange(f_center, f_right)) / (f_right - f_center)

    mel_energy = np.maximum(power_spec @ fb.T, 1e-10)
    log_mel = np.log(mel_energy)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc].T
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
