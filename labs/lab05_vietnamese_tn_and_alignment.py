"""Lab 05: Vietnamese Text Normalization (TTS vs ASR branches), Unicode NFC, and WER/CER."""

from __future__ import annotations

import unicodedata

from speech_pipeline.text_norm import (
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

    nfd = unicodedata.normalize("NFD", "tiếng Việt chuẩn hóa")
    nfc = normalize_unicode_nfc(nfd)
    print(f"NFD len={len(nfd)} vs NFC len={len(nfc)} | NFD==NFC? {nfd == nfc}")
    print("WER/CER (NFD vs NFC raw):", compute_wer_cer(nfc, nfd))
    print(
        "WER/CER (small typo):",
        compute_wer_cer(
            "mô hình nhận dạng tiếng nói tiếng việt",
            "mô hình nhận dạng tiếng nói việt nam",
        ),
    )


if __name__ == "__main__":
    main()
