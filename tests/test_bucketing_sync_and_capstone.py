"""Tests for Modules 7 and 8: bucketing simulation, DuckDB catalog sync, and Speech Capstone."""

from __future__ import annotations

import json
import random
from pathlib import Path

import polars as pl
import yaml

from speech_pipeline.acoustic_qa import TTS_PROFILE, curate_speech_corpus
from speech_pipeline.bucketing_sync import DuckDBSpeechCatalog, simulate_padding_efficiency
from speech_pipeline.capstone import run_speech_capstone
from speech_pipeline.paths import get_sample_data_dir
from speech_pipeline.schemas_splits import compute_file_sha256
from speech_pipeline.text_norm import normalize_vietnamese_for_tts


def test_padding_efficiency_improves_with_bucketing() -> None:
    rng = random.Random(42)
    durs = [rng.uniform(0.8, 2.0) for _ in range(25)] + [rng.uniform(6.0, 12.0) for _ in range(15)]
    res = simulate_padding_efficiency(durs, batch_size=8, max_batch_sec=24.0, seed=42)
    assert res["sorted_fixed"]["batches"] == res["naive"]["batches"]
    assert res["sorted_fixed"]["waste_pct"] < res["naive"]["waste_pct"]
    assert res["bucketed"]["waste_pct"] < res["naive"]["waste_pct"]


def test_duckdb_speech_catalog_incremental_sync(tmp_path: Path) -> None:
    data_dir = get_sample_data_dir()
    raw = [
        json.loads(line)
        for line in (data_dir / "raw_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    kept, _ = curate_speech_corpus(raw, data_dir, TTS_PROFILE)
    for rec in kept:
        rec["transcript_norm"] = normalize_vietnamese_for_tts(rec["transcript"])
        rec["split"] = "train"

    catalog = DuckDBSpeechCatalog(tmp_path / "catalog.duckdb")
    s1 = catalog.sync_records(kept)
    assert s1.added == len(kept) and s1.modified == 0 and s1.deleted == 0

    s2 = catalog.sync_records(kept)
    assert s2.added == 0 and s2.modified == 0 and s2.deleted == 0 and s2.unchanged == len(kept)

    updated = [dict(r) for r in kept[:-1]]
    updated[0]["transcript_norm"] += " (edited)"
    s3 = catalog.sync_records(updated)
    assert s3.added == 0 and s3.modified == 1 and s3.deleted == 1

    updated_spk = [dict(r) for r in updated]
    updated_spk[1]["speaker_id"] = "spk_corrected"
    s4 = catalog.sync_records(updated_spk)
    assert s4.added == 0 and s4.modified == 1 and s4.deleted == 0


def test_speech_capstone_end_to_end_and_idempotency(tmp_path: Path) -> None:
    out_dir = tmp_path / "capstone"
    report_path = tmp_path / "reports" / "latest-quality-report.qmd"

    res1 = run_speech_capstone(
        run_date="2026-12-20",
        data_dir=get_sample_data_dir(),
        output_dir=out_dir,
        report_md=report_path,
        force=True,
    )
    tts_pq = Path(res1["tts_parquet"])
    manifest_path = Path(res1["manifest_json"])
    assert tts_pq.is_file() and manifest_path.is_file() and report_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["content_sha256"] == compute_file_sha256(tts_pq)
    assert manifest["utterance_count"] == pl.read_parquet(tts_pq).height

    report_text = report_path.read_text(encoding="utf-8")
    fm = yaml.safe_load(report_text.split("---", 2)[1])
    assert "title" in fm

    res2 = run_speech_capstone(
        run_date="2026-12-20",
        data_dir=get_sample_data_dir(),
        output_dir=out_dir,
        report_md=report_path,
        force=False,
    )
    assert all(info["skipped"] is True for info in res2["tasks"].values())
