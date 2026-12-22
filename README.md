# Speech Data Engineering Foundations (ASR & TTS)

Repo bài giảng tiếng Việt **local-first**, viết bằng **Quarto** + **Python (`uv`)**, tự động kiểm thử code thực hành, chạy demo speech data pipeline định kỳ và xuất bản lên **GitHub Pages** bằng **GitHub Actions** (thuần CPU, không cần GPU hay tài khoản cloud trả phí).

- **Trang bài giảng trực tuyến:** https://tuandung222.github.io/speech-data-engineering-foundations-winter-2026/
- **Mã nguồn:** https://github.com/tuandung222/speech-data-engineering-foundations-winter-2026

## Nội dung 8 Module

| Module | Chủ đề | Công cụ chính |
| --- | --- | --- |
| 01 | Audio Formats, Codecs & WebDataset Sharding | `soundfile`, WAV/FLAC/OGG, Tar shards, Parquet binary |
| 02 | Phân tích Speech Manifest bằng SQL | DuckDB (speaker duration share, buckets, CPS outliers) |
| 03 | Chuẩn hóa tín hiệu & Energy VAD | `scipy.signal.resample_poly`, dBFS, mono downmix, VAD trim |
| 04 | Acoustic QA & Khử trùng lặp âm thanh | SNR, clipping, effective bandwidth ("fake 24 kHz"), PCM SHA-256 |
| 05 | Text Normalization tiếng Việt & WER/CER | Unicode NFC, tách nhánh TN cho TTS vs ASR, Levenshtein |
| 06 | Schema Contract & Speaker-Disjoint Splits | Pydantic v2, DLQ, chia train/val/test không rò rỉ speaker |
| 07 | Duration Bucketing & Incremental Catalog Sync | Padding waste simulation, DuckDB ACID catalog sync |
| 08 | Capstone Dual-Track (ASR + TTS) & CI/CD DataOps | DAG orchestrator, WebDataset shards, automated Quality Report |

## Cấu trúc thư mục

```text
speech-data-engineering-foundations-winter-2026/
├── .github/workflows/          # Deploy Pages, test labs, daily cron, lint & size guard
├── .devcontainer/              # GitHub Codespaces (Python 3.12 + libsndfile1 + uv + Quarto)
├── docs/                       # 8 bài giảng Quarto (.qmd) có code & biểu đồ matplotlib chạy thật
├── slides/                     # 4 bộ slide thuyết trình Reveal.js
├── labs/                       # 4 script bài tập độc lập
├── reports/                    # Data Quality Report tự động sinh từ Capstone
├── src/speech_pipeline/        # Gói Python cốt lõi (type hints & docstring)
├── tests/                      # Bộ pytest kiểm tra pipeline, workflows và toàn bộ docs/*.qmd
├── data/sample/                # Bộ 48 audio mẫu tổng hợp (~4.8 MB) để CI chạy nhanh
├── _quarto.yml                 # Cấu hình website & sidebar Quarto
├── glossary.qmd                # Từ điển thuật ngữ song ngữ Anh–Việt
├── Makefile                    # Các lệnh tắt thường dùng
└── pyproject.toml              # Dependency quản lý bằng uv
```

## Chạy nhanh trên máy local

```bash
uv sync
make generate-data
make capstone
make labs
make lint
make test
QUARTO_PYTHON=.venv/bin/python quarto preview
```

## Lưu ý & Tuyên bố miễn trừ (Disclaimer)

> Toàn bộ nội dung trong repository này được tổng hợp và hệ thống hóa từ các tài liệu học thuật (academic papers), mã nguồn mở và tài liệu kỹ thuật công khai của **cộng đồng Open-source Academic**, phục vụ mục đích học tập và nghiên cứu. Dự án này **không thuộc về, không đại diện cho và không liên kết với bất kỳ tổ chức hay doanh nghiệp nào**.
