.PHONY: setup generate-data capstone labs lint test render clean

PYTHON := uv run python

setup:
	uv sync

generate-data:
	$(PYTHON) -m speech_pipeline.sample_data

capstone:
	$(PYTHON) -m speech_pipeline.capstone \
		--run-date 2026-12-20 \
		--output-dir artifacts/capstone \
		--report-md reports/latest-quality-report.qmd \
		--force

labs:
	$(PYTHON) labs/lab01_audio_formats_sharding.py
	$(PYTHON) labs/lab04_asr_vs_tts_curation.py
	$(PYTHON) labs/lab05_vietnamese_tn_and_alignment.py
	$(PYTHON) labs/lab06_speaker_disjoint_split.py

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	MPLBACKEND=Agg uv run pytest -v

render:
	QUARTO_PYTHON=.venv/bin/python quarto render

clean:
	rm -rf artifacts _site .quarto .pytest_cache .ruff_cache
