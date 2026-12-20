# Labs thực hành độc lập — Speech Data Engineering

Chạy từng bài lab trực tiếp bằng `uv run python labs/<tên-file>.py`. Mọi file tạm đều được tạo trong `tempfile.TemporaryDirectory()` và tự dọn sau khi kết thúc.

| Lab | File | Mục tiêu |
| --- | --- | --- |
| Lab 01 | `lab01_audio_formats_sharding.py` | So sánh WAV PCM16, FLAC, OGG Vorbis, WebDataset tar và Parquet binary FLAC + đóng shard `.tar` |
| Lab 04 | `lab04_asr_vs_tts_curation.py` | Chạy song song 2 profile QA (`ASR_PROFILE` vs `TTS_PROFILE`), bắt clip fake-24kHz, clipping, silent & exact audio dedup |
| Lab 05 | `lab05_vietnamese_tn_and_alignment.py` | So sánh chuẩn hóa văn bản tiếng Việt nhánh TTS vs ASR, kiểm chứng NFD->NFC và tính WER/CER |
| Lab 06 | `lab06_speaker_disjoint_split.py` | Chia `train`/`val`/`test` không rò rỉ người nói và mô phỏng tiết kiệm padding khi bucket theo thời lượng |
