"""Deterministic synthetic speech-like corpus generator for ASR & TTS labs.

Generates 48 compact audio files (~4.8 MB total on disk as FLAC) plus
``raw_manifest.jsonl`` and ``eval_prompts.jsonl`` with realistic acoustic
anomalies: studio clean, ASR-noisy, fake-24kHz upsampled telephony, clipping,
near-silence, duration/channel outliers, exact duplicates, and text misalignments.
"""

from __future__ import annotations

import json
import random
import shutil
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from speech_pipeline.paths import get_project_root, get_sample_data_dir

__all__ = ["generate_sample_data", "get_project_root", "get_sample_data_dir"]

_CLEAN_TRANSCRIPTS: list[str] = [
    "Hệ thống nhận dạng tiếng nói hoạt động ổn định vào ngày 20/12/2026.",
    "Tốc độ lấy mẫu chuẩn cho mô hình tổng hợp giọng nói là 24kHz.",
    "Độ chính xác nhận dạng tiếng Việt đạt 95% trên tập kiểm thử nội bộ.",
    "Xin chào, hôm nay thời tiết tại TP.HCM nắng nhẹ và gió mát.",
    "Mỗi đoạn âm thanh nên được cắt gọn khoảng lặng đầu và cuối khoảng 100ms.",
    "Mô hình AI này xử lý dữ liệu song song giúp giảm thời gian huấn luyện.",
    "Trọng lượng thiết bị ghi âm di động chỉ khoảng 15kg cả hộp chống sốc.",
    "Chất lượng dữ liệu quyết định trực tiếp độ tự nhiên của hệ thống TTS.",
    "Nhóm nghiên cứu sử dụng định dạng 16kHz mono cho bài toán ASR trực tuyến.",
    "Hãy đảm bảo tập kiểm thử không trùng lặp người nói với tập huấn luyện.",
    "Bản ghi âm phòng thu cần giữ tỷ số tín hiệu trên nhiễu trên 20 decibel.",
    "Chuyển đổi văn bản sang giọng nói đòi hỏi dấu câu rõ ràng để ngắt nhịp.",
    "Khi tải tệp âm thanh lớn, nên đóng gói thành các shard WebDataset gọn nhẹ.",
    "Ngày 15/08/2025, kho dữ liệu mở rộng thêm hơn 120 giờ hội thoại tự nhiên.",
    "Tỷ lệ ký tự sai lệch giảm xuống còn 4% sau khi chuẩn hóa Unicode NFC.",
    "Bộ lọc năng lượng giúp tách bỏ các khoảng lặng kéo dài trước khi train.",
    "Chúng tôi kiểm tra băng thông hiệu dụng để phát hiện tệp nâng tần số giả.",
    "Âm thanh bị méo đỉnh sẽ làm giọng tổng hợp trở nên rè và khó nghe.",
    "Đường ống dữ liệu cần chạy lặp lại an toàn mà không nhân đôi bản ghi.",
    "Dữ liệu thô từ tổng đài thường có băng thông hẹp dưới 4kHz.",
    "Báo cáo chất lượng tự động được xuất bản sau mỗi lần chạy pipeline.",
    "Lưu trữ FLAC nén không mất dữ liệu giúp tiết kiệm hơn một nửa dung lượng.",
    "Cân bằng thời lượng giữa các người nói giúp mô hình tổng quát tốt hơn.",
    "Phân nhóm theo độ dài giúp giảm lãng phí đệm số không trong mỗi batch GPU.",
]

_NOISY_TRANSCRIPTS: list[str] = [
    "Alo nghe rõ không, đường truyền hơi ồn ở khu vực trung tâm.",
    "Đơn hàng mã số 452 dự kiến giao trước 18 giờ ngày mai.",
    "Tàu điện sẽ dừng lại ở ga số 3 trong vòng hai phút nữa.",
    "Xin lỗi vì tiếng gió nền khá lớn khi tôi gọi từ ngoài đường.",
    "Cần kiểm tra lại cấu hình micro trước khi bắt đầu buổi họp trực tuyến.",
    "Khách hàng hỏi về chính sách bảo hành kéo dài 12 tháng cho sản phẩm.",
    "Vui lòng đọc lại địa chỉ giao hàng một lần nữa để nhân viên xác nhận.",
    "Hệ thống tổng đài tự động đang ghi nhận yêu cầu hỗ trợ của bạn.",
]

_EVAL_PROMPTS: list[str] = [
    "Bản tin thời sự buổi sáng cập nhật tình hình giao thông toàn thành phố.",
    "Nghiên cứu mới về xử lý tín hiệu tiếng nói tiếng Việt đạt kết quả khả quan.",
    "Cảm ơn quý khách đã liên hệ trung tâm chăm sóc khách hàng của chúng tôi.",
    "Dự báo thời tiết miền Trung có mưa rào rải rác vào chiều tối nay.",
    "Thuật toán nén không mất dữ liệu bảo toàn trọn vẹn phổ tần số gốc.",
    "Xin vui lòng kiểm tra lại kết nối mạng trước khi thực hiện cuộc gọi.",
    "Các chỉ số đo lường chất lượng âm thanh bao gồm SNR và tỷ lệ clipping.",
    "Tập kiểm thử chuẩn phải được tách biệt hoàn toàn theo từng người nói.",
]


def _synthesize_speech_like(
    rng: np.random.Generator,
    sr: int,
    duration_sec: float,
    *,
    f0_hz: float,
    rich_hf: bool = True,
    noise_level: float = 0.008,
    lead_silence_sec: float = 0.22,
    tail_silence_sec: float = 0.22,
    amplitude: float = 0.55,
    clip_drive: float = 1.0,
) -> np.ndarray:
    """Create a deterministic speech-like waveform with syllable envelope and harmonics."""
    n_samples = max(1, int(round(sr * duration_sec)))
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Subtle pitch contour (intonation)
    pitch_mod = 1.0 + 0.07 * np.sin(2.0 * np.pi * 1.4 * t + rng.uniform(0, 6.28))
    phase = 2.0 * np.pi * np.cumsum(f0_hz * pitch_mod) / sr

    # Voiced harmonics + broadband upper harmonics for realistic studio bandwidth
    signal = (
        0.38 * np.sin(phase)
        + 0.24 * np.sin(2.0 * phase)
        + 0.16 * np.sin(3.0 * phase)
        + 0.12 * np.sin(5.0 * phase)
    )
    if rich_hf and sr >= 16000:
        high_freqs = np.linspace(2200.0, min(8500.0, sr * 0.42), 5)
        for idx, hf in enumerate(high_freqs):
            weight = 0.26 / (1.0 + 0.15 * idx)
            mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * (2.5 + idx * 0.7) * t + idx)
            signal += weight * mod * np.sin(2.0 * np.pi * hf * t + rng.uniform(0, 6.28))

    # Syllable amplitude modulation (~4 syllables/sec)
    syllable_rate = rng.uniform(3.2, 4.8)
    env = np.clip(np.sin(np.pi * syllable_rate * t) ** 2, 0.0, 1.0)
    # Add short pause in middle for longer clips
    if duration_sec >= 2.2:
        p_start = int(0.45 * n_samples)
        p_end = int(0.52 * n_samples)
        env[p_start:p_end] *= 0.05

    # Lead/tail silence gating so VAD & silence trimming have real margins
    lead_n = min(int(lead_silence_sec * sr), n_samples // 4)
    tail_n = min(int(tail_silence_sec * sr), n_samples // 4)
    gate = np.ones(n_samples, dtype=np.float64)
    if lead_n > 0:
        gate[:lead_n] = 0.0
    if tail_n > 0:
        gate[-tail_n:] = 0.0

    clean = signal * env * gate
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-8:
        clean = clean * (amplitude / peak)

    noise = rng.normal(0.0, noise_level, size=n_samples)
    out = (clean + noise) * clip_drive
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _make_fake_24k_telephony(
    rng: np.random.Generator,
    duration_sec: float,
    f0_hz: float,
) -> np.ndarray:
    """Generate 8 kHz narrowband telephony audio (low-pass 3.3 kHz) then upsample to 24 kHz."""
    narrow = _synthesize_speech_like(
        rng,
        sr=8000,
        duration_sec=duration_sec,
        f0_hz=f0_hz,
        rich_hf=False,
        noise_level=0.002,
    )
    t = np.arange(len(narrow), dtype=np.float64) / 8000.0
    # Add realistic mid-band telephony formant energy around 1.8-3.0 kHz (low-pass 3.3 kHz)
    mid_band = 0.22 * np.sin(2.0 * np.pi * 2400.0 * t) + 0.16 * np.sin(2.0 * np.pi * 3050.0 * t)
    narrow_rich = narrow.astype(np.float64) + mid_band * np.clip(np.abs(narrow) * 2.0, 0.0, 1.0)
    sos = butter(6, 3300.0, btype="lowpass", fs=8000, output="sos")
    filtered = sosfiltfilt(sos, narrow_rich)
    upsampled = resample_poly(filtered, 3, 1)
    peak = float(np.max(np.abs(upsampled)))
    if peak > 1e-8:
        upsampled = upsampled * (0.55 / peak)
    return np.clip(upsampled, -1.0, 1.0).astype(np.float32)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_sample_data(output_dir: Path | None = None, seed: int = 42) -> dict[str, Path]:
    """Generate 48 deterministic synthetic speech files and metadata manifests."""
    target_dir = output_dir if output_dir is not None else get_sample_data_dir()
    audio_dir = target_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    speakers = [
        ("spk_01", 125.0, "north"),
        ("spk_02", 215.0, "south"),
        ("spk_03", 142.0, "central"),
        ("spk_04", 232.0, "north"),
        ("spk_05", 118.0, "south"),
        ("spk_06", 205.0, "central"),
        ("spk_07", 155.0, "north"),
        ("spk_08", 248.0, "south"),
    ]

    records: list[dict[str, Any]] = []
    idx = 0

    def add_clip(
        audio: np.ndarray,
        sr: int,
        speaker_id: str,
        region: str,
        text: str,
        source: str,
        tag: str,
        ext: str = "flac",
    ) -> dict[str, Any]:
        nonlocal idx
        idx += 1
        utt_id = f"utt_{idx:03d}"
        filename = f"audio/{utt_id}.{ext}"
        out_path = target_dir / filename
        subtype = "PCM_16" if ext in {"wav", "flac"} else None
        sf.write(out_path, audio, sr, subtype=subtype)
        channels = 1 if audio.ndim == 1 else audio.shape[1]
        rec = {
            "utterance_id": utt_id,
            "audio_path": filename,
            "speaker_id": speaker_id,
            "region": region,
            "source": source,
            "transcript": text,
            "sample_rate": sr,
            "channels": channels,
            "duration_sec": round(len(audio) / float(sr), 3),
            "meta_tag": tag,
        }
        records.append(rec)
        return rec

    # 1. 24 clean studio 24 kHz mono FLAC utterances (TTS & ASR ready)
    clean_paths: list[dict[str, Any]] = []
    for i, text in enumerate(_CLEAN_TRANSCRIPTS):
        spk_id, f0, region = speakers[i % len(speakers)]
        dur = round(py_rng.uniform(2.5, 4.0), 2)
        wav = _synthesize_speech_like(
            np_rng,
            sr=24000,
            duration_sec=dur,
            f0_hz=f0 + py_rng.uniform(-6.0, 6.0),
            rich_hf=True,
            noise_level=0.0012,
        )
        clean_paths.append(add_clip(wav, 24000, spk_id, region, text, "studio_24k", "clean_studio"))

    # 2. 8 noisy ASR-grade 16 kHz mono FLAC utterances (SNR ~8.5-10 dB: pass ASR, fail TTS)
    for i, text in enumerate(_NOISY_TRANSCRIPTS):
        spk_id, f0, region = speakers[(i + 2) % len(speakers)]
        dur = round(py_rng.uniform(2.4, 3.9), 2)
        wav = _synthesize_speech_like(
            np_rng,
            sr=16000,
            duration_sec=dur,
            f0_hz=f0,
            rich_hf=True,
            noise_level=0.065,
        )
        add_clip(wav, 16000, spk_id, region, text, "call_center_16k", "asr_noisy")

    # 3. 3 "fake 24 kHz" upsampled narrowband telephony clips
    fake_texts = [
        "Cuộc gọi này có nhãn 24kHz nhưng thực chất là âm thanh điện thoại 8kHz.",
        "Phổ tần số bị cắt cụt trên 3.4kHz nên không đạt chuẩn huấn luyện TTS.",
        "Cần kiểm tra effective bandwidth thay vì chỉ tin metadata sample rate.",
    ]
    for i, text in enumerate(fake_texts):
        spk_id, f0, region = speakers[(i + 1) % len(speakers)]
        wav = _make_fake_24k_telephony(np_rng, duration_sec=3.1 + i * 0.25, f0_hz=f0)
        add_clip(wav, 24000, spk_id, region, text, "web_scraped_24k", "fake_24k")

    # 4. 3 clipped recordings (~0.9-1.4% samples with |x| >= 0.99: pass ASR, fail TTS)
    clip_texts = [
        "Micro đặt quá sát miệng khiến tín hiệu bị vỡ đỉnh liên tục.",
        "Âm lượng đầu vào khuếch đại quá mức tạo hiện tượng hard clipping.",
        "Đoạn ghi âm này cần bị loại bỏ trước khi đưa vào huấn luyện.",
    ]
    for i, text in enumerate(clip_texts):
        spk_id, f0, region = speakers[(i + 4) % len(speakers)]
        wav = _synthesize_speech_like(
            np_rng,
            sr=24000,
            duration_sec=2.6 + i * 0.2,
            f0_hz=f0,
            rich_hf=True,
            noise_level=0.0015,
            clip_drive=2.8,
        )
        add_clip(wav, 24000, spk_id, region, text, "field_mic", "clipped")

    # 5. 2 near-silent / dead mic recordings
    for i, text in enumerate(
        [
            "Đoạn ghi âm gần như im lặng hoàn toàn do micro bị tắt.",
            "Không có giọng nói rõ ràng trong bản thu này của thiết bị phụ.",
        ]
    ):
        spk_id, _f0, region = speakers[(i + 5) % len(speakers)]
        silent = np_rng.normal(0.0, 0.001, size=int(24000 * 2.0)).astype(np.float32)
        add_clip(silent, 24000, spk_id, region, text, "field_mic", "near_silent")

    # 6. 2 duration / channel outliers (1 too short 0.3s, 1 stereo 44.1 kHz)
    short_wav = _synthesize_speech_like(
        np_rng,
        sr=24000,
        duration_sec=0.3,
        f0_hz=180.0,
        lead_silence_sec=0.02,
        tail_silence_sec=0.02,
    )
    add_clip(short_wav, 24000, "spk_01", "north", "Ừ", "web_scraped_24k", "too_short")

    mono_44k = _synthesize_speech_like(
        np_rng, sr=44100, duration_sec=2.4, f0_hz=195.0, rich_hf=True, noise_level=0.005
    )
    stereo_44k = np.stack([mono_44k, mono_44k * 0.94], axis=1).astype(np.float32)
    add_clip(
        stereo_44k,
        44100,
        "spk_03",
        "central",
        "Bản ghi âm hai kênh stereo 44.1kHz cần được chuyển về mono chuẩn hóa.",
        "podcast_44k",
        "stereo_44k",
    )

    # 7. 3 exact audio duplicates (copy bytes from earlier clean clips with new utterance_id)
    for dup_i in range(3):
        src_rec = clean_paths[dup_i]
        idx += 1
        utt_id = f"utt_{idx:03d}"
        dest_rel = f"audio/{utt_id}.flac"
        shutil.copyfile(target_dir / src_rec["audio_path"], target_dir / dest_rel)
        records.append(
            {
                **src_rec,
                "utterance_id": utt_id,
                "audio_path": dest_rel,
                "source": "reingest_dup",
                "meta_tag": "exact_dup",
            }
        )

    # 8. 3 misaligned transcripts (incl. 1 NFD-decomposed Vietnamese transcript)
    mis_wav_1 = _synthesize_speech_like(np_rng, sr=24000, duration_sec=2.0, f0_hz=160.0)
    add_clip(
        mis_wav_1,
        24000,
        "spk_02",
        "south",
        (
            "Đoạn văn bản này quá dài so với hai giây âm thanh do lỗi căn chỉnh phụ đề "
            "khi ghép nhầm dòng tiếp theo của cuộc phỏng vấn dài vào cùng một mã định danh "
            "dữ liệu huấn luyện mô hình nhận dạng và tổng hợp giọng nói tiếng Việt tự động."
        ),
        "auto_align_err",
        "misaligned_fast",
    )

    mis_wav_2 = _synthesize_speech_like(np_rng, sr=24000, duration_sec=4.2, f0_hz=210.0)
    add_clip(mis_wav_2, 24000, "spk_04", "north", "ờ", "auto_align_err", "misaligned_slow")

    nfd_wav = _synthesize_speech_like(
        np_rng, sr=24000, duration_sec=2.8, f0_hz=145.0, rich_hf=True, noise_level=0.0012
    )
    nfd_text = unicodedata.normalize(
        "NFD", "Văn bản tiếng Việt lưu ở dạng tổ hợp NFD cần chuẩn hóa về NFC trước khi train."
    )
    add_clip(nfd_wav, 24000, "spk_06", "central", nfd_text, "studio_24k", "nfd_unicode")

    manifest_path = target_dir / "raw_manifest.jsonl"
    _write_jsonl(manifest_path, records)

    eval_prompts_path = target_dir / "eval_prompts.jsonl"
    eval_rows = [{"prompt_id": f"eval_{i + 1:02d}", "text": p} for i, p in enumerate(_EVAL_PROMPTS)]
    _write_jsonl(eval_prompts_path, eval_rows)

    return {
        "audio_dir": audio_dir,
        "raw_manifest": manifest_path,
        "eval_prompts": eval_prompts_path,
    }


if __name__ == "__main__":
    paths = generate_sample_data()
    for name, path in paths.items():
        print(f"[generated] {name}: {path}")
