# Ingest Pipeline & Chunking Benchmark

A lightweight document ingestion and chunking evaluation pipeline with flag-selectable chunking strategies and a benchmark comparison report.

## Project Structure

- `ingest/pipeline.py` — Parses documents, chunks text (`fixed` or `sentence`), generates embeddings with metadata, and writes JSON outputs to `store/`.
- `benchmark.py` — Evaluates retrieval hit-rate and average chunk size across strategies and writes `comparison.md`.
- `sample_docs/` — Sample input documents (`.md` / `.txt`).
- `store/` — Generated chunk and embedding JSON files (`chunks_fixed.json`, `chunks_sentence.json`).
- `comparison.md` — Summary comparison table (`strategy × hit-rate × avg chunk size`).

## Setup (PowerShell)

1. Create and activate the virtual environment: `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`
2. Install dependencies: `python -m pip install --upgrade pip` and `pip install numpy scikit-learn`

## Usage

Run ingestion with either chunking strategy:
- `python -m ingest.pipeline --input-dir sample_docs --output-dir store --strategy fixed`
- `python -m ingest.pipeline --input-dir sample_docs --output-dir store --strategy sentence`

Run the benchmark and view `comparison.md`:
- `python benchmark.py`
- `Get-Content comparison.md`

## Deliverable Status
- Verified flag-selectable chunking (ixed vs sentence) and comparison.md metrics.

## Deliverable Status
- Verified flag-selectable chunking (ixed vs sentence) and comparison.md metrics.
