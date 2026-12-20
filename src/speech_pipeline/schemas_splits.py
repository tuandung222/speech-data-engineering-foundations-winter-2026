"""Module 6: Pydantic v2 speech utterance contracts, manifests, and speaker-disjoint splits."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator


class UtteranceRecord(BaseModel):
    """Validated metadata contract for one ASR/TTS training utterance."""

    utterance_id: str = Field(..., min_length=1)
    audio_path: str = Field(..., min_length=1)
    speaker_id: str = Field(..., min_length=1)
    region: Literal["north", "central", "south"]
    sample_rate: int = Field(..., ge=8000, le=96000)
    channels: Literal[1]
    duration_sec: float = Field(..., gt=0.0, le=60.0)
    transcript: str = Field(..., min_length=1)
    transcript_norm: str = Field(..., min_length=1)
    snr_db: float
    bandwidth_hz: float = Field(..., gt=0.0)
    pcm_sha256: str = Field(..., min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")

    @field_validator("transcript", "transcript_norm")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("transcript must not be empty or whitespace only")
        return cleaned


class SpeechDatasetManifest(BaseModel):
    """Versioned manifest tracking speech corpus lineage and SHA-256 fingerprint."""

    dataset_name: str
    track: Literal["asr", "tts"]
    version: str
    run_date: str
    created_at: str
    utterance_count: int = Field(..., ge=0)
    total_duration_sec: float = Field(..., ge=0.0)
    speaker_count: int = Field(..., ge=0)
    content_sha256: str = Field(..., min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    parent_sources: list[str]
    stats: dict[str, Any] = Field(default_factory=dict)


def validate_utterance_records(
    records: list[dict[str, Any]],
) -> tuple[list[UtteranceRecord], list[dict[str, Any]]]:
    """Split candidate speech records into valid ``UtteranceRecord`` items and DLQ errors."""
    valid: list[UtteranceRecord] = []
    rejected: list[dict[str, Any]] = []
    for rec in records:
        try:
            valid.append(UtteranceRecord.model_validate(rec))
        except ValidationError as exc:
            rejected.append(
                {
                    "utterance_id": rec.get("utterance_id", "<missing>"),
                    "errors": [err["msg"] for err in exc.errors()],
                }
            )
    return valid, rejected


def speaker_disjoint_split(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[dict[str, Any]]]:
    """Assign whole speakers greedily to train/val/test to prevent speaker leakage."""
    total_ratio = sum(ratios)
    if total_ratio <= 0:
        raise ValueError("ratios must sum to a positive number")
    norm_ratios = tuple(r / total_ratio for r in ratios)

    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_speaker[str(rec["speaker_id"])].append(rec)

    speakers_sorted = sorted(
        by_speaker.items(),
        key=lambda kv: (-sum(float(r["duration_sec"]) for r in kv[1]), kv[0]),
    )
    total_dur = sum(float(r["duration_sec"]) for r in records)
    targets = {
        "train": total_dur * norm_ratios[0],
        "val": total_dur * norm_ratios[1],
        "test": total_dur * norm_ratios[2],
    }
    current = {"train": 0.0, "val": 0.0, "test": 0.0}
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for _spk_id, spk_rows in speakers_sorted:
        spk_dur = sum(float(r["duration_sec"]) for r in spk_rows)
        # Pick the split currently furthest below its target duration (in ratio terms)
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: ((targets[s] - current[s]) / max(targets[s], 1e-9), targets[s]),
        )
        splits[best_split].extend(spk_rows)
        current[best_split] += spk_dur

    assert_no_speaker_leakage(splits)
    return splits


def assert_no_speaker_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Raise ``ValueError`` if any speaker appears in more than one dataset split."""
    seen: dict[str, str] = {}
    for split_name, rows in splits.items():
        for rec in rows:
            spk = str(rec["speaker_id"])
            if spk in seen and seen[spk] != split_name:
                raise ValueError(f"Speaker leakage detected: {spk} in {seen[spk]} and {split_name}")
            seen[spk] = split_name


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(manifest: SpeechDatasetManifest, path: Path) -> Path:
    """Serialize a ``SpeechDatasetManifest`` to formatted JSON atomically."""
    from speech_pipeline.orchestrator import atomic_write_text

    atomic_write_text(
        json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n",
        path,
    )
    return path
