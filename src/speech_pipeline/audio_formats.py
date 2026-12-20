"""Module 1: Audio codecs/container benchmark and WebDataset tar shard packing."""

from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pa_parquet
import soundfile as sf


def inspect_audio_file(path: Path) -> dict[str, Any]:
    """Read audio container metadata without decoding the entire waveform."""
    info = sf.info(path)
    return {
        "file": path.name,
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "duration_sec": round(float(info.duration), 3),
        "format": info.format,
        "subtype": info.subtype,
        "size_kb": round(path.stat().st_size / 1024.0, 2),
    }


def _total_size_bytes(paths: list[Path]) -> int:
    return sum(p.stat().st_size for p in paths)


def benchmark_audio_formats(audio_paths: list[Path], out_dir: Path) -> list[dict[str, Any]]:
    """Compare WAV PCM16, FLAC, OGG Vorbis, WebDataset tar+FLAC, and Parquet binary FLAC."""
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = [(p.stem, *sf.read(p, dtype="float32")) for p in audio_paths]

    results: list[dict[str, Any]] = []
    wav_bytes = 0

    for fmt_name, ext, subtype in [
        ("wav_pcm16", "wav", "PCM_16"),
        ("flac_lossless", "flac", "PCM_16"),
        ("ogg_vorbis", "ogg", "VORBIS"),
    ]:
        fmt_dir = out_dir / fmt_name
        fmt_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []

        t0 = time.perf_counter()
        for stem, audio, sr in loaded:
            dest = fmt_dir / f"{stem}.{ext}"
            sf.write(dest, audio, sr, subtype=subtype)
            written.append(dest)
        write_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        for path in written:
            _data, _sr = sf.read(path, dtype="float32")
        read_ms = (time.perf_counter() - t1) * 1000.0

        size_b = _total_size_bytes(written)
        if fmt_name == "wav_pcm16":
            wav_bytes = size_b
        results.append(
            {
                "format": fmt_name,
                "clips": len(written),
                "size_kb": round(size_b / 1024.0, 2),
                "ratio_vs_wav": round(size_b / max(1, wav_bytes), 3),
                "write_ms": round(write_ms, 2),
                "read_ms": round(read_ms, 2),
            }
        )

    # WebDataset tar archive containing paired FLAC + JSON metadata
    tar_path = out_dir / "shard-000.tar"
    t0 = time.perf_counter()
    with tarfile.open(tar_path, "w") as tf:
        for stem, audio, sr in loaded:
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format="FLAC", subtype="PCM_16")
            payload = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{stem}.flac")
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

            meta_bytes = json.dumps(
                {"utterance_id": stem, "sample_rate": sr}, ensure_ascii=False
            ).encode("utf-8")
            mi = tarfile.TarInfo(name=f"{stem}.json")
            mi.size = len(meta_bytes)
            tf.addfile(mi, io.BytesIO(meta_bytes))
    wds_write_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with tarfile.open(tar_path, "r|") as tf:
        for member in tf:
            if not member.name.endswith(".flac"):
                continue
            raw = tf.extractfile(member)
            if raw is not None:
                _data, _sr = sf.read(io.BytesIO(raw.read()), dtype="float32")
    wds_read_ms = (time.perf_counter() - t1) * 1000.0

    wds_size = tar_path.stat().st_size
    results.append(
        {
            "format": "webdataset_tar",
            "clips": len(loaded),
            "size_kb": round(wds_size / 1024.0, 2),
            "ratio_vs_wav": round(wds_size / max(1, wav_bytes), 3),
            "write_ms": round(wds_write_ms, 2),
            "read_ms": round(wds_read_ms, 2),
        }
    )

    # Parquet storing encoded FLAC bytes in binary column
    pq_path = out_dir / "audio_bytes.parquet"
    t0 = time.perf_counter()
    flac_blobs: list[bytes] = []
    srs: list[int] = []
    ids: list[str] = []
    for stem, audio, sr in loaded:
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="FLAC", subtype="PCM_16")
        ids.append(stem)
        srs.append(sr)
        flac_blobs.append(buf.getvalue())
    table = pa.table({"utterance_id": ids, "sample_rate": srs, "audio_flac": flac_blobs})
    pa_parquet.write_table(
        table,
        pq_path,
        compression={"utterance_id": "zstd", "sample_rate": "zstd", "audio_flac": "NONE"},
    )
    pq_write_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    read_tbl = pa_parquet.read_table(pq_path)
    for blob in read_tbl["audio_flac"].to_pylist():
        _data, _sr = sf.read(io.BytesIO(blob), dtype="float32")
    pq_read_ms = (time.perf_counter() - t1) * 1000.0

    pq_size = pq_path.stat().st_size
    results.append(
        {
            "format": "parquet_flac",
            "clips": len(loaded),
            "size_kb": round(pq_size / 1024.0, 2),
            "ratio_vs_wav": round(pq_size / max(1, wav_bytes), 3),
            "write_ms": round(pq_write_ms, 2),
            "read_ms": round(pq_read_ms, 2),
        }
    )
    return results


def pack_webdataset_shards(
    records: list[dict[str, Any]],
    audio_root: Path,
    out_dir: Path,
    shard_size: int = 16,
) -> list[Path]:
    """Pack paired ``<utt_id>.flac`` and ``<utt_id>.json`` entries into tar shards."""
    if shard_size <= 0:
        raise ValueError("shard_size must be a positive integer")
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[Path] = []

    for shard_idx in range(0, len(records), shard_size):
        chunk = records[shard_idx : shard_idx + shard_size]
        shard_path = out_dir / f"shard-{shard_idx // shard_size:04d}.tar"
        with tarfile.open(shard_path, "w") as tf:
            for rec in chunk:
                utt_id = rec["utterance_id"]
                audio_bytes = (audio_root / rec["audio_path"]).read_bytes()
                audio_info = tarfile.TarInfo(name=f"{utt_id}.flac")
                audio_info.size = len(audio_bytes)
                tf.addfile(audio_info, io.BytesIO(audio_bytes))

                meta_bytes = json.dumps(rec, ensure_ascii=False).encode("utf-8")
                meta_info = tarfile.TarInfo(name=f"{utt_id}.json")
                meta_info.size = len(meta_bytes)
                tf.addfile(meta_info, io.BytesIO(meta_bytes))
        shard_paths.append(shard_path)

    return shard_paths
