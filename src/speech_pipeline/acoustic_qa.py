"""Module 4: Acoustic QA metrics, ASR vs TTS curation profiles, and PCM SHA-256 deduplication."""

from __future__ import annotations

import hashlib
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from speech_pipeline.signal_prep import compute_frame_rms_db, to_mono
from speech_pipeline.text_norm import normalize_unicode_nfc


@dataclass(frozen=True)
class AcousticMetrics:
    """Objective waveform quality metrics computed without any neural model."""

    duration_sec: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    clipping_ratio: float
    silence_ratio: float
    estimated_snr_db: float
    effective_bandwidth_hz: float
    pcm_sha256: str


@dataclass(frozen=True)
class QualityProfile:
    """Threshold profile separating lenient ASR curation from strict studio TTS curation."""

    name: str
    min_sr: int
    min_duration_sec: float
    max_duration_sec: float
    min_rms_dbfs: float
    max_clipping_ratio: float
    max_silence_ratio: float
    min_snr_db: float
    min_bandwidth_hz: float
    require_mono: bool = True
    min_cps: float = 4.0
    max_cps: float = 32.0


ASR_PROFILE = QualityProfile(
    name="asr",
    min_sr=8000,
    min_duration_sec=0.5,
    max_duration_sec=30.0,
    min_rms_dbfs=-42.0,
    max_clipping_ratio=0.02,
    max_silence_ratio=0.75,
    min_snr_db=8.0,
    min_bandwidth_hz=1800.0,
    require_mono=True,
    min_cps=4.0,
    max_cps=30.0,
)

TTS_PROFILE = QualityProfile(
    name="tts",
    min_sr=22050,
    min_duration_sec=1.2,
    max_duration_sec=15.0,
    min_rms_dbfs=-35.0,
    max_clipping_ratio=0.005,
    max_silence_ratio=0.50,
    min_snr_db=20.0,
    min_bandwidth_hz=5500.0,
    require_mono=True,
    min_cps=6.0,
    max_cps=28.0,
)


def compute_effective_bandwidth_hz(audio: np.ndarray, sr: int, rolloff: float = 0.95) -> float:
    """Return the frequency (Hz) below which ``rolloff`` of cumulative spectral power lies."""
    mono = to_mono(audio)
    if mono.size < 64 or sr <= 0:
        return 0.0
    windowed = mono * np.hanning(mono.size).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(windowed)) ** 2
    total_power = float(np.sum(spectrum))
    if total_power <= 1e-18:
        return 0.0
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
    cdf = np.cumsum(spectrum) / total_power
    idx = int(np.searchsorted(cdf, rolloff))
    idx = min(idx, freqs.size - 1)
    return round(float(freqs[idx]), 1)


def compute_pcm_sha256(audio: np.ndarray, sr: int | None = None) -> str:
    """Hash quantized int16 mono PCM samples (and optional sample rate) for exact dedup."""
    mono = to_mono(audio)
    pcm16 = np.clip(np.round(mono * 32768.0), -32768, 32767).astype("<i2")
    digest = hashlib.sha256()
    if sr is not None:
        digest.update(struct.pack("<I", int(sr)))
    digest.update(pcm16.tobytes())
    return digest.hexdigest()


def measure_acoustic_quality(
    audio: np.ndarray,
    sr: int,
    channels: int = 1,
) -> AcousticMetrics:
    """Measure RMS, clipping, silence, frame-energy SNR, bandwidth, and PCM SHA-256."""
    mono = to_mono(audio)
    dur = mono.size / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
    rms_dbfs = 20.0 * np.log10(max(rms, 1e-9))
    clipping_ratio = float(np.mean(np.abs(mono) >= 0.99)) if mono.size else 0.0

    frame_db = compute_frame_rms_db(mono, sr, frame_ms=25.0, hop_ms=10.0)
    silence_ratio = float(np.mean(frame_db < -35.0)) if frame_db.size else 1.0

    frame_pow = 10.0 ** (frame_db / 10.0)
    p90 = float(np.percentile(frame_pow, 90))
    p10 = float(np.percentile(frame_pow, 10))
    est_snr = 10.0 * np.log10(max(p90, 1e-12) / max(p10, 1e-12))

    bw_hz = compute_effective_bandwidth_hz(mono, sr, rolloff=0.95)
    pcm_hash = compute_pcm_sha256(mono, sr=sr)

    return AcousticMetrics(
        duration_sec=round(dur, 3),
        sample_rate=int(sr),
        channels=int(channels),
        rms_dbfs=round(rms_dbfs, 2),
        clipping_ratio=round(clipping_ratio, 5),
        silence_ratio=round(silence_ratio, 3),
        estimated_snr_db=round(est_snr, 2),
        effective_bandwidth_hz=bw_hz,
        pcm_sha256=pcm_hash,
    )


def check_acoustic_profile(metrics: AcousticMetrics, profile: QualityProfile) -> tuple[bool, str]:
    """Evaluate measured metrics against a ``QualityProfile`` and return ``(passed, reason)``."""
    if profile.require_mono and metrics.channels != 1:
        return False, "non_mono"
    if metrics.sample_rate < profile.min_sr:
        return False, "low_sample_rate"
    if metrics.duration_sec < profile.min_duration_sec:
        return False, "too_short"
    if metrics.duration_sec > profile.max_duration_sec:
        return False, "too_long"
    if metrics.rms_dbfs < profile.min_rms_dbfs:
        return False, "near_silent"
    if metrics.clipping_ratio > profile.max_clipping_ratio:
        return False, "clipped"
    if metrics.silence_ratio > profile.max_silence_ratio:
        return False, "too_much_silence"
    if metrics.estimated_snr_db < profile.min_snr_db:
        return False, "low_snr"
    if metrics.effective_bandwidth_hz < profile.min_bandwidth_hz:
        return False, "narrow_bandwidth"
    return True, "ok"


def curate_speech_corpus(
    records: list[dict[str, Any]],
    audio_root: Path,
    profile: QualityProfile,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run acoustic QA, PCM SHA-256 deduplication, and speaking-rate alignment filtering."""
    reject_reasons: Counter[str] = Counter()
    after_acoustic: list[dict[str, Any]] = []

    for rec in records:
        audio_file = audio_root / rec["audio_path"]
        audio, sr = sf.read(audio_file, dtype="float32")
        channels = 1 if audio.ndim == 1 else audio.shape[1]
        metrics = measure_acoustic_quality(audio, sr, channels=channels)
        passed, reason = check_acoustic_profile(metrics, profile)
        if not passed:
            reject_reasons[reason] += 1
            continue
        enriched = {
            **rec,
            "duration_sec": metrics.duration_sec,
            "sample_rate": metrics.sample_rate,
            "channels": metrics.channels,
            "rms_dbfs": metrics.rms_dbfs,
            "clipping_ratio": metrics.clipping_ratio,
            "silence_ratio": metrics.silence_ratio,
            "snr_db": metrics.estimated_snr_db,
            "bandwidth_hz": metrics.effective_bandwidth_hz,
            "pcm_sha256": metrics.pcm_sha256,
        }
        after_acoustic.append(enriched)

    # Exact audio deduplication by PCM SHA-256
    seen_hashes: set[str] = set()
    after_dedup: list[dict[str, Any]] = []
    dup_removed = 0
    for rec in after_acoustic:
        digest = rec["pcm_sha256"]
        if digest in seen_hashes:
            dup_removed += 1
            continue
        seen_hashes.add(digest)
        after_dedup.append(rec)

    # Speaking-rate alignment check (normalize Unicode NFC first so NFD marks don't inflate CPS)
    kept: list[dict[str, Any]] = []
    align_removed = 0
    for rec in after_dedup:
        dur = float(rec["duration_sec"])
        nfc_text = normalize_unicode_nfc(str(rec.get("transcript", ""))).strip()
        cps = len(nfc_text) / max(dur, 1e-6)
        if cps < profile.min_cps or cps > profile.max_cps:
            align_removed += 1
            continue
        kept.append({**rec, "chars_per_sec": round(cps, 2)})

    total_sec = round(sum(float(r["duration_sec"]) for r in kept), 2)
    stats: dict[str, Any] = {
        "profile": profile.name,
        "input_count": len(records),
        "acoustic_removed": len(records) - len(after_acoustic),
        "after_acoustic_count": len(after_acoustic),
        "audio_dup_removed": dup_removed,
        "after_dedup_count": len(after_dedup),
        "alignment_removed": align_removed,
        "reject_reasons": dict(reject_reasons),
        "output_count": len(kept),
        "total_duration_sec": total_sec,
        "retention_rate_pct": round(100.0 * len(kept) / len(records), 2) if records else 0.0,
    }
    return kept, stats
