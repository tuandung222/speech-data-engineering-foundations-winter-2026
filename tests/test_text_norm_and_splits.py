"""Tests for Modules 5 and 6: Vietnamese TN, Unicode NFC, WER/CER, Pydantic, and splits."""

from __future__ import annotations

import json
import unicodedata

import pytest

from speech_pipeline.acoustic_qa import ASR_PROFILE, curate_speech_corpus
from speech_pipeline.paths import get_sample_data_dir
from speech_pipeline.schemas_splits import (
    assert_no_speaker_leakage,
    speaker_disjoint_split,
    validate_utterance_records,
)
from speech_pipeline.text_norm import (
    compute_wer_cer,
    normalize_unicode_nfc,
    normalize_vietnamese_for_asr,
    normalize_vietnamese_for_tts,
    vi_number_to_words,
)


def test_vietnamese_number_words_and_tn_branches() -> None:
    assert vi_number_to_words(0) == "không"
    assert vi_number_to_words(15) == "mười lăm"
    assert vi_number_to_words(21) == "hai mươi mốt"
    assert vi_number_to_words(24) == "hai mươi tư"
    assert vi_number_to_words(25) == "hai mươi lăm"
    assert vi_number_to_words(105) == "một trăm lẻ năm"
    assert vi_number_to_words(2026) == "hai nghìn không trăm hai mươi sáu"

    raw = "Ngày 20/12/2026, độ chính xác ASR tại TP.HCM đạt 95% trên 16kHz!"
    tts_out = normalize_vietnamese_for_tts(raw)
    asr_out = normalize_vietnamese_for_asr(raw)

    assert "!" in tts_out and "," in tts_out
    assert tts_out.startswith("Ngày ")
    assert "thành phố Hồ Chí Minh" in tts_out
    assert "!" not in asr_out and "," not in asr_out
    assert asr_out == asr_out.lower()
    assert "chín mươi lăm phần trăm" in asr_out
    assert normalize_vietnamese_for_asr("Cắt tại 3.4kHz và 16000 Hz!") == (
        "cắt tại ba phẩy bốn ki lô héc và mười sáu nghìn héc"
    )
    assert "_" not in normalize_vietnamese_for_asr("utt_001_test")


def test_unicode_nfd_nfc_and_wer_cer() -> None:
    nfd = unicodedata.normalize("NFD", "tiếng Việt chuẩn hóa")
    nfc = normalize_unicode_nfc(nfd)
    assert nfd != nfc
    assert compute_wer_cer(nfc, nfd) == {"wer": 0.0, "cer": 0.0}

    err = compute_wer_cer("xin chào quý khách", "xin chào bạn")
    assert err["wer"] > 0.0 and err["cer"] > 0.0


def test_validate_utterance_records_dlq() -> None:
    candidates = [
        {
            "utterance_id": "ok",
            "audio_path": "audio/utt_001.flac",
            "speaker_id": "spk_01",
            "region": "north",
            "sample_rate": 24000,
            "channels": 1,
            "duration_sec": 3.0,
            "transcript": "Xin chào.",
            "transcript_norm": "Xin chào.",
            "snr_db": 25.0,
            "bandwidth_hz": 7500.0,
            "pcm_sha256": "a" * 64,
        },
        {
            "utterance_id": "stereo_bad",
            "audio_path": "audio/utt_002.flac",
            "speaker_id": "spk_01",
            "region": "north",
            "sample_rate": 44100,
            "channels": 2,
            "duration_sec": 3.0,
            "transcript": "Stereo.",
            "transcript_norm": "Stereo.",
            "snr_db": 25.0,
            "bandwidth_hz": 7500.0,
            "pcm_sha256": "b" * 64,
        },
    ]
    valid, rejected = validate_utterance_records(candidates)
    assert [v.utterance_id for v in valid] == ["ok"]
    assert [r["utterance_id"] for r in rejected] == ["stereo_bad"]

    bad_hex = [{**candidates[0], "utterance_id": "bad_hex", "pcm_sha256": "!" * 64}]
    v2, r2 = validate_utterance_records(bad_hex)
    assert v2 == [] and [r["utterance_id"] for r in r2] == ["bad_hex"]


def test_speaker_disjoint_split_and_leakage_guard() -> None:
    data_dir = get_sample_data_dir()
    raw = [
        json.loads(line)
        for line in (data_dir / "raw_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    kept, _ = curate_speech_corpus(raw, data_dir, ASR_PROFILE)
    splits = speaker_disjoint_split(kept, ratios=(0.7, 0.15, 0.15))
    assert_no_speaker_leakage(splits)
    assert all(len(rows) > 0 for rows in splits.values())

    leaked = {"train": [kept[0]], "val": [], "test": [kept[0]]}
    with pytest.raises(ValueError, match="Speaker leakage"):
        assert_no_speaker_leakage(leaked)

    # Skewed 3-speaker case must still populate all 3 splits in ratio terms
    skewed = [
        {"speaker_id": "s1", "duration_sec": 50.0},
        {"speaker_id": "s2", "duration_sec": 30.0},
        {"speaker_id": "s3", "duration_sec": 20.0},
    ]
    skewed_splits = speaker_disjoint_split(skewed, ratios=(0.7, 0.15, 0.15))
    assert all(len(rows) == 1 for rows in skewed_splits.values())
