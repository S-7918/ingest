from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from ingest.pipeline import embed_texts

EVAL_QUERIES = [
    {"query": "How long do refresh tokens last?", "expected_source": "sample_docs/auth.md"},
    {"query": "What HTTP status code means rate limit exceeded?", "expected_source": "sample_docs/rate_limits.md"},
    {"query": "How many requests per minute are allowed?", "expected_source": "sample_docs/rate_limits.md"},
]


def evaluate_strategy(store_file: Path) -> dict:
    data = json.loads(store_file.read_text(encoding="utf-8"))
    strategy = data[0]["metadata"]["strategy"]
    avg_chunk_size = float(np.mean([row["metadata"]["char_len"] for row in data]))

    doc_vecs = np.array([row["embedding"] for row in data], dtype=np.float32)
    query_vecs = embed_texts([q["query"] for q in EVAL_QUERIES])

    hits = 0
    for q_vec, item in zip(query_vecs, EVAL_QUERIES):
        scores = doc_vecs @ q_vec
        best_idx = int(np.argmax(scores))
        predicted_source = data[best_idx]["metadata"]["source"]
        if predicted_source == item["expected_source"]:
            hits += 1

    hit_rate = hits / len(EVAL_QUERIES)
    return {
        "strategy": strategy,
        "hit_rate": f"{hit_rate:.2%}",
        "avg_chunk_size": f"{avg_chunk_size:.1f} chars",
    }


def main() -> None:
    store_dir = Path("store")
    results = [
        evaluate_strategy(store_dir / "chunks_fixed.json"),
        evaluate_strategy(store_dir / "chunks_sentence.json"),
    ]

    lines = [
        "# Chunking Strategy Comparison",
        "",
        "| strategy | hit-rate | avg chunk size |",
        "| --- | --- | --- |",
    ]
    for r in results:
        lines.append(f"| {r['strategy']} | {r['hit_rate']} | {r['avg_chunk_size']} |")

    report_path = Path("comparison.md")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
