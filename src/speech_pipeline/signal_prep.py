"""Module 3: Signal standardization, polyphase resampling, RMS energy, and VAD trimming."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 NumPy array (preserving channels if stereo)."""
    data, sr = sf.read(path, dtype="float32")
    return data, int(sr)


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel waveform to 1D float32 mono."""
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    return np.mean(audio, axis=1, dtype=np.float32)


def standardize_audio(
    audio: np.ndarray,
    sr: int,
    target_sr: int = 16000,
    peak_dbfs: float = -1.0,
) -> tuple[np.ndarray, int]:
    """Downmix to mono, resample via polyphase FIR filter, and peak-normalize."""
    mono = to_mono(audio)
    if sr != target_sr:
        common = gcd(int(sr), int(target_sr))
        up = int(target_sr) // common
        down = int(sr) // common
        mono = resample_poly(mono, up, down).astype(np.float32)

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1e-8:
        target_amp = 10.0 ** (peak_dbfs / 20.0)
        mono = (mono * (target_amp / peak)).astype(np.float32)
    return np.clip(mono, -1.0, 1.0), int(target_sr)


def compute_frame_rms_db(
    audio: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Compute short-time RMS energy in dBFS across overlapping frames."""
    mono = to_mono(audio)
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if mono.size < frame_len:
        rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
        return np.array([20.0 * np.log10(max(rms, 1e-9))], dtype=np.float32)

    n_frames = 1 + (mono.size - frame_len) // hop_len
    energies = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = mono[i * hop_len : i * hop_len + frame_len]
        rms = float(np.sqrt(np.mean(seg * seg)))
        energies[i] = 20.0 * np.log10(max(rms, 1e-9))
    return energies


def detect_speech_segments_vad(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -35.0,
    hop_ms: float = 10.0,
    frame_ms: float = 25.0,
    pad_ms: float = 120.0,
    min_speech_ms: float = 200.0,
) -> list[tuple[float, float]]:
    """Detect voiced speech intervals ``(start_sec, end_sec)`` using energy thresholding."""
    mono = to_mono(audio)
    duration_sec = mono.size / float(sr) if sr > 0 else 0.0
    if mono.size == 0:
        return []

    rms_db = compute_frame_rms_db(mono, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    active = rms_db >= threshold_db
    hop_sec = hop_ms / 1000.0
    pad_sec = pad_ms / 1000.0
    min_sec = min_speech_ms / 1000.0

    raw_segments: list[tuple[float, float]] = []
    start_idx: int | None = None
    for idx, flag in enumerate(active):
        if flag and start_idx is None:
            start_idx = idx
        elif not flag and start_idx is not None:
            voiced_start = start_idx * hop_sec
            voiced_end = min(duration_sec, (idx - 1) * hop_sec + frame_ms / 1000.0)
            if voiced_end - voiced_start >= min_sec:
                s = max(0.0, voiced_start - pad_sec)
                e = min(duration_sec, voiced_end + pad_sec)
                raw_segments.append((s, e))
            start_idx = None
    if start_idx is not None:
        voiced_start = start_idx * hop_sec
        if duration_sec - voiced_start >= min_sec:
            s = max(0.0, voiced_start - pad_sec)
            raw_segments.append((s, duration_sec))

    # Merge overlapping padded segments
    merged: list[tuple[float, float]] = []
    for s, e in raw_segments:
        if merged and s <= merged[-1][1]:
            merged[-1] = (round(merged[-1][0], 3), round(max(merged[-1][1], e), 3))
        else:
            merged.append((round(s, 3), round(e, 3)))
    return merged


def trim_silence_vad(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -35.0,
    pad_ms: float = 120.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Trim leading and trailing silence around the detected speech region."""
    mono = to_mono(audio)
    orig_dur = mono.size / float(sr) if sr > 0 else 0.0
    segments = detect_speech_segments_vad(
        mono, sr, threshold_db=threshold_db, pad_ms=pad_ms, min_speech_ms=150.0
    )
    if not segments:
        return mono, {
            "orig_sec": round(orig_dur, 3),
            "trimmed_sec": round(orig_dur, 3),
            "removed_ratio": 0.0,
        }
    s_idx = int(round(segments[0][0] * sr))
    e_idx = min(mono.size, int(round(segments[-1][1] * sr)))
    trimmed = mono[s_idx:e_idx]
    trim_dur = trimmed.size / float(sr)
    removed_ratio = (orig_dur - trim_dur) / orig_dur if orig_dur > 0 else 0.0
    return trimmed, {
        "orig_sec": round(orig_dur, 3),
        "trimmed_sec": round(trim_dur, 3),
        "removed_ratio": round(removed_ratio, 3),
    }
