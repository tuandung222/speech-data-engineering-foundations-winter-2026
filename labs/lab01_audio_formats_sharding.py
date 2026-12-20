"""Lab 01: Benchmark WAV, FLAC, OGG Vorbis, WebDataset tar, and Parquet binary FLAC."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from speech_pipeline.audio_formats import benchmark_audio_formats, pack_webdataset_shards
from speech_pipeline.paths import get_sample_data_dir


def main() -> None:
    data_dir = get_sample_data_dir()
    rows = [
        json.loads(line)
        for line in (data_dir / "raw_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_audio = [data_dir / r["audio_path"] for r in rows[:16]]
    print(f"Benchmarking audio formats on {len(sample_audio)} clips...\n")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        bench = benchmark_audio_formats(sample_audio, tmp_path / "bench")
        header = (
            f"{'Format':<16} {'Clips':>5} {'Size (KB)':>10} {'Ratio':>8} "
            f"{'Write ms':>10} {'Read ms':>9}"
        )
        print(header)
        print("-" * len(header))
        for r in bench:
            print(
                f"{r['format']:<16} {r['clips']:>5} {r['size_kb']:>10.2f} "
                f"{r['ratio_vs_wav']:>8.3f} {r['write_ms']:>10.2f} {r['read_ms']:>9.2f}"
            )

        shards = pack_webdataset_shards(rows[:32], data_dir, tmp_path / "shards", shard_size=16)
        print(f"\nPacked {len(shards)} WebDataset shards: {[s.name for s in shards]}")


if __name__ == "__main__":
    main()
