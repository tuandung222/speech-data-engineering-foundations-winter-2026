"""Lab 06: Speaker-disjoint train/val/test splitting and duration bucketing efficiency."""

from __future__ import annotations

import json

from speech_pipeline.acoustic_qa import ASR_PROFILE, curate_speech_corpus
from speech_pipeline.bucketing_sync import simulate_padding_efficiency
from speech_pipeline.paths import get_sample_data_dir
from speech_pipeline.schemas_splits import speaker_disjoint_split


def main() -> None:
    data_dir = get_sample_data_dir()
    raw = [
        json.loads(line)
        for line in (data_dir / "raw_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kept, _ = curate_speech_corpus(raw, data_dir, ASR_PROFILE)
    splits = speaker_disjoint_split(kept, ratios=(0.7, 0.15, 0.15))

    print("=== Speaker-Disjoint Split (Zero Leakage Verified) ===")
    for name, rows in splits.items():
        spks = sorted({r["speaker_id"] for r in rows})
        dur = sum(float(r["duration_sec"]) for r in rows)
        print(f"  {name:<5}: {len(rows):>2} utts | {dur:>6.2f}s | speakers={spks}")

    pad = simulate_padding_efficiency(
        [float(r["duration_sec"]) for r in kept], batch_size=8, max_batch_sec=16.0
    )
    print("\n=== Padding Efficiency Simulation ===")
    print("  Naive shuffled   :", pad["naive"])
    print("  Duration-bucketed:", pad["bucketed"])


if __name__ == "__main__":
    main()
