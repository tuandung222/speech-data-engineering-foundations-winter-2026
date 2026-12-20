"""Tests for Modules 3 and 4: signal prep, VAD, acoustic QA, fake-24kHz detection, and PCM dedup."""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf

from speech_pipeline.acoustic_qa import (
    ASR_PROFILE,
    TTS_PROFILE,
    curate_speech_corpus,
    measure_acoustic_quality,
)
from speech_pipeline.paths import get_sample_data_dir
from speech_pipeline.signal_prep import (
    detect_speech_segments_vad,
    load_audio,
    standardize_audio,
    trim_silence_vad,
)


def _load_manifest() -> list[dict]:
    path = get_sample_data_dir() / "raw_manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_standardize_stereo_and_vad_trim() -> None:
    data_dir = get_sample_data_dir()
    rows = _load_manifest()

    stereo_rec = next(r for r in rows if r["meta_tag"] == "stereo_44k")
    wav, sr = load_audio(data_dir / stereo_rec["audio_path"])
    assert wav.ndim == 2 and sr == 44100
    std, std_sr = standardize_audio(wav, sr, target_sr=16000, peak_dbfs=-1.0)
    assert std.ndim == 1 and std_sr == 16000
    assert np.isclose(np.max(np.abs(std)), 10.0 ** (-1.0 / 20.0), atol=0.02)

    clean_rec = next(r for r in rows if r["meta_tag"] == "clean_studio")
    c_wav, c_sr = load_audio(data_dir / clean_rec["audio_path"])
    segs = detect_speech_segments_vad(c_wav, c_sr, threshold_db=-35.0, pad_ms=120.0)
    assert len(segs) >= 1
    trimmed, stats = trim_silence_vad(c_wav, c_sr, threshold_db=-35.0, pad_ms=120.0)
    assert 0 < len(trimmed) <= len(c_wav)
    assert stats["trimmed_sec"] <= stats["orig_sec"]


def test_acoustic_metrics_catch_anomalies() -> None:
    data_dir = get_sample_data_dir()
    rows = _load_manifest()

    def measure_tag(tag: str):
        rec = next(r for r in rows if r["meta_tag"] == tag)
        audio, sr = sf.read(data_dir / rec["audio_path"], dtype="float32")
        ch = 1 if audio.ndim == 1 else audio.shape[1]
        return measure_acoustic_quality(audio, sr, channels=ch)

    clean_m = measure_tag("clean_studio")
    fake_m = measure_tag("fake_24k")
    clip_m = measure_tag("clipped")
    silent_m = measure_tag("near_silent")

    assert clean_m.effective_bandwidth_hz > 5500.0
    assert fake_m.sample_rate == 24000
    assert fake_m.effective_bandwidth_hz < 4000.0  # Narrowband 8 kHz caught!
    assert clip_m.clipping_ratio > TTS_PROFILE.max_clipping_ratio
    assert silent_m.rms_dbfs < -45.0


def test_dual_track_asr_vs_tts_curation() -> None:
    data_dir = get_sample_data_dir()
    rows = _load_manifest()

    asr_kept, asr_stats = curate_speech_corpus(rows, data_dir, ASR_PROFILE)
    tts_kept, tts_stats = curate_speech_corpus(rows, data_dir, TTS_PROFILE)

    assert len(asr_kept) > len(tts_kept)
    assert asr_stats["audio_dup_removed"] >= 3
    assert tts_stats["audio_dup_removed"] >= 3
    assert asr_stats["reject_reasons"].get("non_mono", 0) >= 1
    assert asr_stats["reject_reasons"].get("narrow_bandwidth", 0) == 0
    assert tts_stats["reject_reasons"].get("narrow_bandwidth", 0) >= 3
    assert tts_stats["reject_reasons"].get("clipped", 0) >= 3
    assert tts_stats["reject_reasons"].get("near_silent", 0) >= 2
    assert asr_stats["alignment_removed"] == 2
    assert tts_stats["alignment_removed"] == 2
    assert sum(asr_stats["reject_reasons"].values()) == asr_stats["acoustic_removed"]
    assert sum(tts_stats["reject_reasons"].values()) == tts_stats["acoustic_removed"]
    assert any(r["utterance_id"] == "utt_048" for r in asr_kept)
    assert any(r["utterance_id"] == "utt_048" for r in tts_kept)
    assert all(r["bandwidth_hz"] >= 5500.0 for r in tts_kept)
    assert all(r["sample_rate"] >= 22050 for r in tts_kept)


def test_vad_rejects_short_impulse_click() -> None:
    sr = 24000
    wav = np.zeros(sr, dtype=np.float32)
    wav[sr // 2 : sr // 2 + 5] = 0.9  # ~0.2 ms transient click
    assert detect_speech_segments_vad(wav, sr, threshold_db=-35.0, min_speech_ms=200.0) == []
