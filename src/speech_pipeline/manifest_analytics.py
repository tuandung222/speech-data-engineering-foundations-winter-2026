"""Module 2: DuckDB SQL analytics over speech manifests (speakers, durations, CPS outliers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb


def _read_expr(manifest_path: Path) -> str:
    escaped = str(manifest_path).replace("'", "''")
    if manifest_path.suffix.lower() == ".parquet":
        return f"read_parquet('{escaped}')"
    return f"read_json_auto('{escaped}')"


def summarize_by_speaker(manifest_path: Path) -> list[dict[str, Any]]:
    """Aggregate utterance count, duration share %, and average speaking rate per speaker."""
    source = _read_expr(manifest_path)
    query = f"""
        WITH per_spk AS (
            SELECT
                speaker_id,
                ANY_VALUE(region) AS region,
                COUNT(*) AS utterances,
                ROUND(SUM(duration_sec), 2) AS total_sec,
                ROUND(AVG(duration_sec), 2) AS avg_dur_sec,
                ROUND(AVG(LENGTH(transcript) / NULLIF(duration_sec, 0.0)), 2) AS avg_cps
            FROM {source}
            GROUP BY speaker_id
        )
        SELECT
            speaker_id,
            region,
            utterances,
            total_sec,
            ROUND(100.0 * total_sec / NULLIF(SUM(total_sec) OVER (), 0.0), 2) AS share_pct,
            avg_dur_sec,
            avg_cps
        FROM per_spk
        ORDER BY total_sec DESC, speaker_id
    """
    with duckdb.connect(":memory:") as conn:
        rel = conn.execute(query)
        cols = [d[0] for d in rel.description]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]


def compute_duration_buckets(manifest_path: Path) -> list[dict[str, Any]]:
    """Group utterances into standard ASR/TTS duration buckets."""
    source = _read_expr(manifest_path)
    query = f"""
        SELECT
            CASE
                WHEN duration_sec < 1.0 THEN '01_<1s'
                WHEN duration_sec < 3.0 THEN '02_1-3s'
                WHEN duration_sec < 6.0 THEN '03_3-6s'
                ELSE '04_>6s'
            END AS bucket,
            COUNT(*) AS utterances,
            ROUND(SUM(duration_sec), 2) AS total_sec
        FROM {source}
        GROUP BY bucket
        ORDER BY bucket
    """
    with duckdb.connect(":memory:") as conn:
        rel = conn.execute(query)
        cols = [d[0] for d in rel.description]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]


def detect_speaking_rate_outliers(
    manifest_path: Path,
    min_cps: float = 5.0,
    max_cps: float = 28.0,
) -> list[dict[str, Any]]:
    """Flag audio/transcript pairs whose speaking rate falls outside ``[min_cps, max_cps]``."""
    source = _read_expr(manifest_path)
    query = f"""
        SELECT
            utterance_id,
            speaker_id,
            duration_sec,
            LENGTH(transcript) AS char_len,
            ROUND(LENGTH(transcript) / NULLIF(duration_sec, 0.0), 2) AS chars_per_sec,
            meta_tag
        FROM {source}
        WHERE (LENGTH(transcript) / NULLIF(duration_sec, 0.0)) < {float(min_cps)}
           OR (LENGTH(transcript) / NULLIF(duration_sec, 0.0)) > {float(max_cps)}
        ORDER BY chars_per_sec DESC
    """
    with duckdb.connect(":memory:") as conn:
        rel = conn.execute(query)
        cols = [d[0] for d in rel.description]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]
