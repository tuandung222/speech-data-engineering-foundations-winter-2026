"""Module 7: Duration bucketing efficiency simulation and incremental DuckDB speech catalog."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb


@dataclass(frozen=True)
class CatalogSyncStats:
    """Summary counts from one incremental speech catalog synchronization."""

    added: int
    modified: int
    deleted: int
    unchanged: int
    total: int


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def simulate_padding_efficiency(
    durations: list[float],
    batch_size: int = 8,
    max_batch_sec: float = 20.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare naive shuffled fixed batching vs duration-bucketed dynamic batching."""
    if not durations:
        return {"naive": {}, "bucketed": {}}
    rng = random.Random(seed)
    shuffled = list(durations)
    rng.shuffle(shuffled)

    # Naive fixed-size shuffled batching
    naive_batches = [shuffled[i : i + batch_size] for i in range(0, len(shuffled), batch_size)]
    naive_total_sec = sum(max(b) * len(b) for b in naive_batches)
    real_sec = sum(durations)
    naive_pad_sec = naive_total_sec - real_sec

    # Apples-to-apples length-sorted fixed-size batching (same batch count as naive)
    sorted_durs = sorted(durations)
    sorted_fixed_batches = [
        sorted_durs[i : i + batch_size] for i in range(0, len(sorted_durs), batch_size)
    ]
    sorted_fixed_total_sec = sum(max(b) * len(b) for b in sorted_fixed_batches)
    sorted_fixed_pad_sec = sorted_fixed_total_sec - real_sec

    # Length-sorted dynamic frame-budget batching (bucketed by duration)
    bucket_batches: list[list[float]] = []
    cur: list[float] = []
    for d in sorted_durs:
        projected = max(cur + [d]) * (len(cur) + 1)
        if cur and projected > max_batch_sec:
            bucket_batches.append(cur)
            cur = [d]
        else:
            cur.append(d)
    if cur:
        bucket_batches.append(cur)

    bucket_total_sec = sum(max(b) * len(b) for b in bucket_batches)
    bucket_pad_sec = bucket_total_sec - real_sec

    return {
        "real_speech_sec": round(real_sec, 2),
        "naive": {
            "batches": len(naive_batches),
            "padded_total_sec": round(naive_total_sec, 2),
            "waste_sec": round(naive_pad_sec, 2),
            "waste_pct": round(100.0 * naive_pad_sec / naive_total_sec, 2),
        },
        "sorted_fixed": {
            "batches": len(sorted_fixed_batches),
            "padded_total_sec": round(sorted_fixed_total_sec, 2),
            "waste_sec": round(sorted_fixed_pad_sec, 2),
            "waste_pct": round(100.0 * sorted_fixed_pad_sec / sorted_fixed_total_sec, 2),
        },
        "bucketed": {
            "batches": len(bucket_batches),
            "padded_total_sec": round(bucket_total_sec, 2),
            "waste_sec": round(bucket_pad_sec, 2),
            "waste_pct": round(100.0 * bucket_pad_sec / bucket_total_sec, 2),
        },
    }


class DuckDBSpeechCatalog:
    """Transactional DuckDB catalog supporting incremental add/modify/delete sync."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS utterances (
                    utterance_id VARCHAR PRIMARY KEY,
                    speaker_id VARCHAR NOT NULL,
                    audio_sha256 VARCHAR NOT NULL,
                    text_sha256 VARCHAR NOT NULL,
                    duration_sec DOUBLE NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    snr_db DOUBLE NOT NULL,
                    bandwidth_hz DOUBLE NOT NULL,
                    split VARCHAR NOT NULL,
                    updated_at VARCHAR NOT NULL
                )
                """
            )

    def sync_records(self, records: list[dict[str, Any]]) -> CatalogSyncStats:
        """Incrementally sync curated utterance records inside one ACID transaction."""
        incoming = {str(r["utterance_id"]): r for r in records}
        added = 0
        modified = 0
        deleted = 0
        unchanged = 0
        now_iso = datetime.now(UTC).isoformat()

        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                existing_rows = conn.execute(
                    "SELECT utterance_id, speaker_id, audio_sha256, text_sha256, split "
                    "FROM utterances"
                ).fetchall()
                existing = {r[0]: (r[1], r[2], r[3], r[4]) for r in existing_rows}

                for utt_id in sorted(set(existing) - set(incoming)):
                    conn.execute("DELETE FROM utterances WHERE utterance_id = ?", [utt_id])
                    deleted += 1

                for utt_id, rec in sorted(incoming.items()):
                    spk_id = str(rec["speaker_id"])
                    a_hash = str(rec["pcm_sha256"])
                    t_hash = _text_sha256(str(rec.get("transcript_norm", rec["transcript"])))
                    split_name = str(rec.get("split", "train"))

                    if existing.get(utt_id) == (spk_id, a_hash, t_hash, split_name):
                        unchanged += 1
                        continue
                    if utt_id in existing:
                        modified += 1
                    else:
                        added += 1

                    conn.execute(
                        """
                        INSERT INTO utterances (
                            utterance_id, speaker_id, audio_sha256, text_sha256,
                            duration_sec, sample_rate, snr_db, bandwidth_hz, split, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (utterance_id) DO UPDATE SET
                            speaker_id = excluded.speaker_id,
                            audio_sha256 = excluded.audio_sha256,
                            text_sha256 = excluded.text_sha256,
                            duration_sec = excluded.duration_sec,
                            sample_rate = excluded.sample_rate,
                            snr_db = excluded.snr_db,
                            bandwidth_hz = excluded.bandwidth_hz,
                            split = excluded.split,
                            updated_at = excluded.updated_at
                        """,
                        [
                            utt_id,
                            spk_id,
                            a_hash,
                            t_hash,
                            float(rec["duration_sec"]),
                            int(rec["sample_rate"]),
                            float(rec["snr_db"]),
                            float(rec["bandwidth_hz"]),
                            split_name,
                            now_iso,
                        ],
                    )
                total = int(conn.execute("SELECT COUNT(*) FROM utterances").fetchone()[0])
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return CatalogSyncStats(
            added=added,
            modified=modified,
            deleted=deleted,
            unchanged=unchanged,
            total=total,
        )
