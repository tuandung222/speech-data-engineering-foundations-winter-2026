"""Module 8: End-to-end dual-track Speech Capstone pipeline (ASR + TTS) and Quality Report."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from speech_pipeline.acoustic_qa import ASR_PROFILE, TTS_PROFILE, curate_speech_corpus
from speech_pipeline.audio_formats import pack_webdataset_shards
from speech_pipeline.bucketing_sync import DuckDBSpeechCatalog, simulate_padding_efficiency
from speech_pipeline.orchestrator import (
    PipelineRunner,
    TaskSpec,
    atomic_write_parquet,
    atomic_write_text,
)
from speech_pipeline.paths import get_project_root, get_sample_data_dir
from speech_pipeline.schemas_splits import (
    SpeechDatasetManifest,
    compute_file_sha256,
    speaker_disjoint_split,
    validate_utterance_records,
    write_manifest,
)
from speech_pipeline.text_norm import normalize_vietnamese_for_asr, normalize_vietnamese_for_tts


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _format_reasons(reasons: dict[str, int]) -> str:
    if not reasons:
        return "| *(không có)* | 0 |"
    return "\n".join(f"| `{k}` | {v} |" for k, v in sorted(reasons.items()))


def _render_report_qmd(
    *,
    run_id: str,
    run_date: str,
    asr_stats: dict[str, Any],
    tts_stats: dict[str, Any],
    split_summary: dict[str, Any],
    padding_info: dict[str, Any],
    catalog_stats: dict[str, Any],
    manifest_info: dict[str, Any],
) -> str:
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    asr_reasons = _format_reasons(asr_stats.get("reject_reasons", {}))
    tts_reasons = _format_reasons(tts_stats.get("reject_reasons", {}))
    a, t = asr_stats, tts_stats
    tr, va, te = split_summary["train"], split_summary["val"], split_summary["test"]
    pn, ps, pb = padding_info["naive"], padding_info.get("sorted_fixed"), padding_info["bucketed"]
    asr_kept_cell = f"**{a['output_count']} ({a['retention_rate_pct']}%)**"
    tts_kept_cell = f"**{t['output_count']} ({t['retention_rate_pct']}%)**"
    naive_row = (
        f"| Naive shuffled (fixed-8) | {pn['batches']} | {pn['padded_total_sec']} "
        f"| {pn['waste_sec']} | {pn['waste_pct']}% |"
    )
    sorted_row = (
        f"| Sorted fixed-size (fixed-8) | {ps['batches']} | {ps['padded_total_sec']} "
        f"| {ps['waste_sec']} | {ps['waste_pct']}% |"
        if ps
        else ""
    )
    bucket_row = (
        f"| **Duration-bucketed** | **{pb['batches']}** | **{pb['padded_total_sec']}** "
        f"| **{pb['waste_sec']}** | **{pb['waste_pct']}%** |"
    )
    pad_rows = "\n".join(r for r in (naive_row, sorted_row, bucket_row) if r)

    return f"""---
title: "Speech Data Quality Report - Dual-Track ASR & TTS"
subtitle: "Báo cáo tự động sinh cho lần chạy {run_date}"
---

::: {{.callout-note}}
**Run ID:** `{run_id}` · **Ngày dữ liệu:** `{run_date}` · **Thời điểm sinh:** `{generated_at}`

Báo cáo được sinh tự động bởi `python -m speech_pipeline.capstone`
và xuất bản lên GitHub Pages qua GitHub Actions.
:::

## 1. So sánh Phễu Lọc Dual-Track: ASR vs TTS

| Chỉ số | ASR Track (lenient) | TTS Track (studio strict) |
| --- | ---: | ---: |
| Đầu vào (`raw_manifest.jsonl`) | {a["input_count"]} | {t["input_count"]} |
| Loại bởi Acoustic QA | {a["acoustic_removed"]} | {t["acoustic_removed"]} |
| Loại trùng audio (PCM SHA-256) | {a["audio_dup_removed"]} | {t["audio_dup_removed"]} |
| Loại lệch audio–text (CPS) | {a["alignment_removed"]} | {t["alignment_removed"]} |
| **Đầu ra giữ lại** | {asr_kept_cell} | {tts_kept_cell} |
| **Tổng thời lượng sạch (s)** | **{a["total_duration_sec"]} s** | **{t["total_duration_sec"]} s** |

### Chi tiết lý do loại Acoustic QA - ASR Track

| Lý do | Số clip |
| --- | ---: |
{asr_reasons}

### Chi tiết lý do loại Acoustic QA - TTS Track

| Lý do | Số clip |
| --- | ---: |
{tts_reasons}

## 2. Speaker-Disjoint Split (TTS Track - Zero Leakage)

| Tập | Số utterance | Tổng thời lượng (s) | Số speaker |
| --- | ---: | ---: | ---: |
| `train` | {tr["count"]} | {tr["sec"]} | {tr["speakers"]} |
| `val` | {va["count"]} | {va["sec"]} | {va["speakers"]} |
| `test` | {te["count"]} | {te["sec"]} | {te["speakers"]} |

## 3. Hiệu quả Duration Bucketing (giảm lãng phí Padding GPU)

| Chiến lược batch | Số batch | Tổng giây padding | Giây lãng phí | Tỷ lệ |
| --- | ---: | ---: | ---: | ---: |
{pad_rows}

## 4. Đồng bộ Speech Catalog (DuckDB) & Dấu vân tay Manifest

| Thuộc tính | Giá trị |
| --- | --- |
| Utterances thêm mới (`added`) | {catalog_stats["added"]} |
| Cập nhật / Xóa | {catalog_stats["modified"]} / {catalog_stats["deleted"]} |
| Tổng bản ghi trong `speech_catalog.duckdb` | **{catalog_stats["total"]}** |
| Số WebDataset tar shards (`tts_shards/`) | **{manifest_info["shard_count"]}** |
| TTS Manifest SHA-256 | `{manifest_info["tts_sha256"]}` |
| ASR Manifest SHA-256 | `{manifest_info["asr_sha256"]}` |
"""


def run_speech_capstone(
    *,
    run_date: str = "2026-12-20",
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    report_md: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run the dual-track ASR & TTS Speech Capstone DAG and return output paths."""
    resolved_data = data_dir if data_dir is not None else get_sample_data_dir()
    resolved_out = (
        output_dir if output_dir is not None else get_project_root() / "artifacts" / "capstone"
    )
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_report = (
        report_md if report_md is not None else resolved_out / "latest-quality-report.qmd"
    )

    run_id = f"speech-capstone-{run_date}"
    asr_parquet = resolved_out / "asr_manifest.parquet"
    tts_parquet = resolved_out / "tts_manifest.parquet"
    manifest_json = resolved_out / "manifest.json"
    shards_dir = resolved_out / "tts_shards"
    catalog_db = resolved_out / "speech_catalog.duckdb"
    state_dir = resolved_out / ".pipeline_state"

    def task_ingest(ctx: dict[str, Any]) -> dict[str, Any]:
        raw_records = _read_jsonl(resolved_data / "raw_manifest.jsonl")
        ctx["raw_records"] = raw_records
        return {"raw_count": len(raw_records)}

    def task_curate_asr(ctx: dict[str, Any]) -> dict[str, Any]:
        raw_records = ctx.get("raw_records") or _read_jsonl(resolved_data / "raw_manifest.jsonl")
        kept, stats = curate_speech_corpus(raw_records, resolved_data, ASR_PROFILE)
        for rec in kept:
            rec["transcript_norm"] = normalize_vietnamese_for_asr(rec["transcript"])
        valid, rejected = validate_utterance_records(kept)
        rows = [v.model_dump() for v in valid]
        atomic_write_parquet(pl.DataFrame(rows), asr_parquet)
        stats["rejected_schema"] = len(rejected)
        stats["output_count"] = len(rows)
        stats["total_duration_sec"] = round(sum(float(r["duration_sec"]) for r in rows), 2)
        stats["retention_rate_pct"] = (
            round(100.0 * len(rows) / stats["input_count"], 2) if stats["input_count"] else 0.0
        )
        atomic_write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "asr_stats.json",
        )
        ctx["asr_rows"] = rows
        ctx["asr_stats"] = stats
        return {"output_count": len(rows), "asr_sha256": compute_file_sha256(asr_parquet)}

    def task_curate_tts(ctx: dict[str, Any]) -> dict[str, Any]:
        raw_records = ctx.get("raw_records") or _read_jsonl(resolved_data / "raw_manifest.jsonl")
        kept, stats = curate_speech_corpus(raw_records, resolved_data, TTS_PROFILE)
        for rec in kept:
            rec["transcript_norm"] = normalize_vietnamese_for_tts(rec["transcript"])
        valid, rejected = validate_utterance_records(kept)
        rows = [v.model_dump() for v in valid]
        stats["rejected_schema"] = len(rejected)
        stats["output_count"] = len(rows)
        stats["total_duration_sec"] = round(sum(float(r["duration_sec"]) for r in rows), 2)
        stats["retention_rate_pct"] = (
            round(100.0 * len(rows) / stats["input_count"], 2) if stats["input_count"] else 0.0
        )
        atomic_write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "tts_rows.json",
        )
        atomic_write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "tts_stats.json",
        )
        ctx["tts_rows"] = rows
        ctx["tts_stats"] = stats
        return {"output_count": len(rows)}

    def task_split_and_shard(ctx: dict[str, Any]) -> dict[str, Any]:
        tts_rows = ctx.get("tts_rows") or json.loads(
            (resolved_out / "tts_rows.json").read_text(encoding="utf-8")
        )
        splits = speaker_disjoint_split(tts_rows, ratios=(0.7, 0.15, 0.15))
        tagged_rows: list[dict[str, Any]] = []
        split_summary: dict[str, Any] = {}
        for split_name, s_rows in splits.items():
            for row in s_rows:
                tagged_rows.append({**row, "split": split_name})
            split_summary[split_name] = {
                "count": len(s_rows),
                "sec": round(sum(float(r["duration_sec"]) for r in s_rows), 2),
                "speakers": len({r["speaker_id"] for r in s_rows}),
            }

        df_tts = pl.DataFrame(tagged_rows)
        atomic_write_parquet(df_tts, tts_parquet)
        if shards_dir.exists():
            for stale_tar in shards_dir.glob("*.tar"):
                stale_tar.unlink()
        shard_paths = pack_webdataset_shards(tagged_rows, resolved_data, shards_dir, shard_size=12)
        padding_info = simulate_padding_efficiency(
            [float(r["duration_sec"]) for r in tagged_rows], batch_size=8, max_batch_sec=14.0
        )

        tts_sha = compute_file_sha256(tts_parquet)
        asr_sha = compute_file_sha256(asr_parquet)
        manifest = SpeechDatasetManifest(
            dataset_name="speech_de_foundations_tts",
            track="tts",
            version=f"v{run_date.replace('-', '')}",
            run_date=run_date,
            created_at=datetime.now(UTC).isoformat(),
            utterance_count=df_tts.height,
            total_duration_sec=round(sum(float(r["duration_sec"]) for r in tagged_rows), 2),
            speaker_count=len({r["speaker_id"] for r in tagged_rows}),
            content_sha256=tts_sha,
            parent_sources=["raw_manifest.jsonl"],
            stats={"splits": split_summary, "padding": padding_info, "asr_sha256": asr_sha},
        )
        write_manifest(manifest, manifest_json)

        bundle = {
            "tagged_rows": tagged_rows,
            "split_summary": split_summary,
            "padding_info": padding_info,
            "manifest_info": {
                "shard_count": len(shard_paths),
                "tts_sha256": tts_sha,
                "asr_sha256": asr_sha,
            },
        }
        atomic_write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "split_bundle.json",
        )
        ctx.update(bundle)
        return {"shard_count": len(shard_paths), "tts_sha256": tts_sha}

    def task_sync_catalog(ctx: dict[str, Any]) -> dict[str, Any]:
        tagged_rows = (
            ctx.get("tagged_rows")
            or json.loads((resolved_out / "split_bundle.json").read_text(encoding="utf-8"))[
                "tagged_rows"
            ]
        )
        catalog = DuckDBSpeechCatalog(catalog_db)
        c_stats = catalog.sync_records(tagged_rows)
        info = {
            "added": c_stats.added,
            "modified": c_stats.modified,
            "deleted": c_stats.deleted,
            "unchanged": c_stats.unchanged,
            "total": c_stats.total,
        }
        atomic_write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n",
            resolved_out / "catalog_stats.json",
        )
        ctx["catalog_stats"] = info
        return info

    def task_generate_report(ctx: dict[str, Any]) -> dict[str, Any]:
        asr_stats = ctx.get("asr_stats") or json.loads(
            (resolved_out / "asr_stats.json").read_text(encoding="utf-8")
        )
        tts_stats = ctx.get("tts_stats") or json.loads(
            (resolved_out / "tts_stats.json").read_text(encoding="utf-8")
        )
        bundle = json.loads((resolved_out / "split_bundle.json").read_text(encoding="utf-8"))
        catalog_stats = ctx.get("catalog_stats") or json.loads(
            (resolved_out / "catalog_stats.json").read_text(encoding="utf-8")
        )
        qmd = _render_report_qmd(
            run_id=run_id,
            run_date=run_date,
            asr_stats=asr_stats,
            tts_stats=tts_stats,
            split_summary=bundle["split_summary"],
            padding_info=bundle["padding_info"],
            catalog_stats=catalog_stats,
            manifest_info=bundle["manifest_info"],
        )
        atomic_write_text(qmd, resolved_report)
        return {"report_path": str(resolved_report)}

    tasks = [
        TaskSpec(name="ingest", fn=task_ingest, retries=1),
        TaskSpec(name="curate_asr_track", fn=task_curate_asr, deps=("ingest",), retries=1),
        TaskSpec(name="curate_tts_track", fn=task_curate_tts, deps=("ingest",), retries=1),
        TaskSpec(
            name="split_and_shard_tts",
            fn=task_split_and_shard,
            deps=("curate_asr_track", "curate_tts_track"),
            retries=1,
        ),
        TaskSpec(
            name="sync_catalog", fn=task_sync_catalog, deps=("split_and_shard_tts",), retries=1
        ),
        TaskSpec(
            name="generate_report", fn=task_generate_report, deps=("sync_catalog",), retries=1
        ),
    ]

    runner = PipelineRunner(state_dir=state_dir)
    task_results = runner.run(tasks, run_id=run_id, force=force)
    return {
        "run_id": run_id,
        "output_dir": str(resolved_out),
        "asr_parquet": str(asr_parquet),
        "tts_parquet": str(tts_parquet),
        "manifest_json": str(manifest_json),
        "catalog_db": str(catalog_db),
        "shards_dir": str(shards_dir),
        "report_md": str(resolved_report),
        "tasks": task_results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run dual-track Speech ASR/TTS Capstone pipeline.")
    parser.add_argument("--run-date", default="2026-12-20", help="Logical run date (YYYY-MM-DD).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_project_root() / "artifacts" / "capstone",
        help="Directory for pipeline outputs and checkpoints.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=get_project_root() / "reports" / "latest-quality-report.qmd",
        help="Output path for the generated Quarto/Markdown report.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-run all tasks ignoring checkpoints."
    )
    args = parser.parse_args(argv)
    result = run_speech_capstone(
        run_date=args.run_date,
        output_dir=args.output_dir,
        report_md=args.report_md,
        force=args.force,
    )
    print(f"[speech-capstone] Completed {result['run_id']}")
    print(f"  ASR Parquet : {result['asr_parquet']}")
    print(f"  TTS Parquet : {result['tts_parquet']}")
    print(f"  Manifest    : {result['manifest_json']}")
    print(f"  Catalog DB  : {result['catalog_db']}")
    print(f"  Report QMD  : {result['report_md']}")


if __name__ == "__main__":
    main()
