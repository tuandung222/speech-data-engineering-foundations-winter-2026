"""Lab 05: Vietnamese Text Normalization (TTS vs ASR branches), Unicode NFC, and WER/CER."""

from __future__ import annotations

import json

from speech_pipeline.paths import get_sample_data_dir
from speech_pipeline.text_norm import (
    _levenshtein,
    compute_wer_cer,
    normalize_unicode_nfc,
    normalize_vietnamese_for_asr,
    normalize_vietnamese_for_tts,
)


def main() -> None:
    samples = [
        "Ngày 20/12/2026, độ chính xác ASR tại TP.HCM đạt 95% trên dữ liệu 16kHz.",
        "Tốc độ lấy mẫu TTS chuẩn là 24kHz, trọng lượng micro 15kg, cắt lặng 100ms.",
    ]
    print("=== TTS vs ASR Text Normalization ===")
    for s in samples:
        print("RAW:", s)
        print("TTS:", normalize_vietnamese_for_tts(s))
        print("ASR:", normalize_vietnamese_for_asr(s))
        print()

    manifest = [
        json.loads(line)
        for line in (get_sample_data_dir() / "raw_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    nfd_rec = next(r for r in manifest if r["meta_tag"] == "nfd_unicode")
    raw_nfd = nfd_rec["transcript"]
    clean_nfc = normalize_unicode_nfc(raw_nfd)
    naive_cer = _levenshtein(list(clean_nfc), list(raw_nfd)) / len(clean_nfc)
    safe_metrics = compute_wer_cer(clean_nfc, raw_nfd)
    print(f"=== Unicode NFD Trap ({nfd_rec['utterance_id']}) ===")
    print(f"NFD len={len(raw_nfd)} vs NFC len={len(clean_nfc)} | NFD==NFC? {raw_nfd == clean_nfc}")
    print(f"naive_cer (without NFC)  : {naive_cer:.4f}")
    print(f"safe_metrics (with NFC)  : {safe_metrics}")
    print(
        "WER/CER (small typo):",
        compute_wer_cer(
            "mô hình nhận dạng tiếng nói tiếng việt",
            "mô hình nhận dạng tiếng nói việt nam",
        ),
    )


if __name__ == "__main__":
    main()
