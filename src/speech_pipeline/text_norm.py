"""Module 5: Vietnamese text normalization (TTS vs ASR branches) and Levenshtein WER/CER."""

from __future__ import annotations

import re
import unicodedata

_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]

_ABBREV_MAP: dict[str, str] = {
    "TP.HCM": "thành phố Hồ Chí Minh",
    "AI": "ây ai",
    "ASR": "ây ét a",
    "TTS": "ti ti ét",
    "SNR": "ét en a",
    "FLAC": "phờ lác",
}

_UNIT_MAP: dict[str, str] = {
    "kHz": "ki lô héc",
    "Hz": "héc",
    "kg": "ki lô gam",
    "ms": "mi li giây",
    "dB": "đề xi ben",
}

_DECIMAL_RE = re.compile(r"\b(\d+)[.,](\d+)\s*(%|kHz|Hz|kg|ms|dB)?\b")
_DATE_RE = re.compile(r"(?i)(?:ngày\s+)?\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_PCT_RE = re.compile(r"\b(\d+)%")
_UNIT_RE = re.compile(r"\b(\d+)\s*(kHz|Hz|kg|ms|dB)\b")
_NUM_RE = re.compile(r"\b\d{1,6}\b")
_PUNCT_RE = re.compile(r"[^\w\s]|_", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_unicode_nfc(text: str) -> str:
    """Convert Vietnamese text (including NFD decomposed marks) to canonical NFC form."""
    return unicodedata.normalize("NFC", text)


def _read_two_digits(n: int) -> str:
    tens, ones = divmod(n, 10)
    if tens == 0:
        return _DIGITS[ones]
    if tens == 1:
        if ones == 0:
            return "mười"
        if ones == 5:
            return "mười lăm"
        return f"mười {_DIGITS[ones]}"
    head = f"{_DIGITS[tens]} mươi"
    if ones == 0:
        return head
    if ones == 1:
        return f"{head} mốt"
    if ones == 4:
        return f"{head} tư"
    if ones == 5:
        return f"{head} lăm"
    return f"{head} {_DIGITS[ones]}"


def _read_three_digits(n: int) -> str:
    hundreds, rem = divmod(n, 100)
    if hundreds == 0:
        return _read_two_digits(rem)
    head = f"{_DIGITS[hundreds]} trăm"
    if rem == 0:
        return head
    if rem < 10:
        return f"{head} lẻ {_DIGITS[rem]}"
    return f"{head} {_read_two_digits(rem)}"


def vi_number_to_words(n: int) -> str:
    """Convert non-negative integers up to 999,999 into spoken Vietnamese words."""
    if n < 0 or n > 999_999:
        raise ValueError("vi_number_to_words supports integers in [0, 999999]")
    if n < 10:
        return _DIGITS[n]
    if n < 100:
        return _read_two_digits(n)
    if n < 1000:
        return _read_three_digits(n)
    thousands, rem = divmod(n, 1000)
    head = f"{_read_three_digits(thousands)} nghìn"
    if rem == 0:
        return head
    if rem < 10:
        return f"{head} không trăm lẻ {_DIGITS[rem]}"
    if rem < 100:
        return f"{head} không trăm {_read_two_digits(rem)}"
    return f"{head} {_read_three_digits(rem)}"


def _read_fraction_digits(frac: str) -> str:
    if len(frac) == 1 or frac.startswith("0"):
        return " ".join(_DIGITS[int(ch)] for ch in frac)
    return vi_number_to_words(int(frac))


def _expand_decimal(match: re.Match[str]) -> str:
    whole = vi_number_to_words(int(match.group(1)))
    frac = _read_fraction_digits(match.group(2))
    unit = match.group(3)
    if unit == "%":
        return f"{whole} phẩy {frac} phần trăm"
    if unit:
        return f"{whole} phẩy {frac} {_UNIT_MAP[unit]}"
    return f"{whole} phẩy {frac}"


def _expand_date(match: re.Match[str]) -> str:
    prefix = "Ngày" if match.group(0).startswith("N") else "ngày"
    return (
        f"{prefix} {vi_number_to_words(int(match.group(1)))} "
        f"tháng {vi_number_to_words(int(match.group(2)))} "
        f"năm {vi_number_to_words(int(match.group(3)))}"
    )


def _expand_common_tokens(text: str) -> str:
    out = normalize_unicode_nfc(text)
    for abbr, spoken in _ABBREV_MAP.items():
        if "." in abbr:
            out = out.replace(abbr, spoken)
        else:
            out = re.sub(rf"\b{re.escape(abbr)}\b", spoken, out)

    out = _DATE_RE.sub(_expand_date, out)
    out = _DECIMAL_RE.sub(_expand_decimal, out)
    out = _PCT_RE.sub(lambda m: f"{vi_number_to_words(int(m.group(1)))} phần trăm", out)
    out = _UNIT_RE.sub(
        lambda m: f"{vi_number_to_words(int(m.group(1)))} {_UNIT_MAP[m.group(2)]}",
        out,
    )
    out = _NUM_RE.sub(lambda m: vi_number_to_words(int(m.group(0))), out)
    return _WS_RE.sub(" ", out).strip()


def normalize_vietnamese_for_tts(text: str) -> str:
    """Normalize text for TTS training: expand numbers/units/dates while keeping punctuation."""
    return _expand_common_tokens(text)


def normalize_vietnamese_for_asr(text: str) -> str:
    """Normalize text for ASR targets/eval: lowercase, expand spoken forms, strip punctuation."""
    expanded = _expand_common_tokens(text).lower()
    no_punct = _PUNCT_RE.sub(" ", expanded)
    return _WS_RE.sub(" ", no_punct).strip()


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer_cer(ref: str, hyp: str) -> dict[str, float]:
    """Compute exact Word Error Rate (WER) and Character Error Rate (CER) after NFC cleanup."""
    ref_norm = _WS_RE.sub(" ", normalize_unicode_nfc(ref).strip())
    hyp_norm = _WS_RE.sub(" ", normalize_unicode_nfc(hyp).strip())
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _levenshtein(ref_words, hyp_words) / max(1, len(ref_words))

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    cer = _levenshtein(ref_chars, hyp_chars) / max(1, len(ref_chars))
    return {"wer": round(wer, 4), "cer": round(cer, 4)}
