"""Tests for Modules 1 and 2: audio formats, WebDataset sharding, and DuckDB manifest analytics."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from speech_pipeline.audio_formats import (
    benchmark_audio_formats,
    inspect_audio_file,
    pack_webdataset_shards,
)
from speech_pipeline.manifest_analytics import (
    compute_duration_buckets,
    detect_speaking_rate_outliers,
    summarize_by_speaker,
)
from speech_pipeline.paths import get_sample_data_dir


def _load_manifest() -> list[dict]:
    path = get_sample_data_dir() / "raw_manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_inspect_and_benchmark_audio_formats(tmp_path: Path) -> None:
    data_dir = get_sample_data_dir()
    rows = _load_manifest()
    first = inspect_audio_file(data_dir / rows[0]["audio_path"])
    assert first["sample_rate"] == 24000
    assert first["channels"] == 1
    assert first["duration_sec"] > 1.0

    sample_paths = [data_dir / r["audio_path"] for r in rows[:8]]
    bench = benchmark_audio_formats(sample_paths, tmp_path / "bench")
    names = [r["format"] for r in bench]
    assert names == ["wav_pcm16", "flac_lossless", "ogg_vorbis", "webdataset_tar", "parquet_flac"]
    by_name = {r["format"]: r for r in bench}
    assert by_name["wav_pcm16"]["ratio_vs_wav"] == 1.0
    assert by_name["flac_lossless"]["size_kb"] < by_name["wav_pcm16"]["size_kb"]


def test_pack_webdataset_shards(tmp_path: Path) -> None:
    data_dir = get_sample_data_dir()
    rows = _load_manifest()[:10]
    shards = pack_webdataset_shards(rows, data_dir, tmp_path / "shards", shard_size=4)
    assert len(shards) == 3
    with tarfile.open(shards[0], "r") as tf:
        members = tf.getnames()
    assert len(members) == 8  # 4 flac + 4 json

    with pytest.raises(ValueError, match="positive"):
        pack_webdataset_shards(rows, data_dir, tmp_path / "bad", shard_size=0)


def test_duckdb_manifest_analytics() -> None:
    manifest_path = get_sample_data_dir() / "raw_manifest.jsonl"
    spk_rows = summarize_by_speaker(manifest_path)
    assert len(spk_rows) == 8
    share_sum = sum(r["share_pct"] for r in spk_rows)
    assert 99.5 <= share_sum <= 100.5

    buckets = compute_duration_buckets(manifest_path)
    assert sum(b["utterances"] for b in buckets) == 48

    outliers = detect_speaking_rate_outliers(manifest_path, min_cps=5.0, max_cps=28.0)
    tags = {o["meta_tag"] for o in outliers}
    assert "misaligned_fast" in tags
    assert "misaligned_slow" in tags
