"""Lab 04: Dual-track Speech QA comparing lenient ASR profile vs strict studio TTS profile."""

from __future__ import annotations

import json

from speech_pipeline.acoustic_qa import ASR_PROFILE, TTS_PROFILE, curate_speech_corpus
from speech_pipeline.paths import get_sample_data_dir


def main() -> None:
    data_dir = get_sample_data_dir()
    rows = [
        json.loads(line)
        for line in (data_dir / "raw_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for profile in (ASR_PROFILE, TTS_PROFILE):
        kept, stats = curate_speech_corpus(rows, data_dir, profile)
        print(f"=== PROFILE: {profile.name.upper()} ===")
        print(f"  Input            : {stats['input_count']} clips")
        print(f"  Acoustic removed : {stats['acoustic_removed']} {stats['reject_reasons']}")
        assert sum(stats["reject_reasons"].values()) == stats["acoustic_removed"]
        print(f"  PCM dup removed  : {stats['audio_dup_removed']}")
        print(f"  Align removed    : {stats['alignment_removed']}")
        print(
            f"  Output kept      : {len(kept)} ({stats['retention_rate_pct']}%) "
            f"| total_dur={stats['total_duration_sec']}s\n"
        )


if __name__ == "__main__":
    main()
