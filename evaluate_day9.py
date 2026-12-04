from __future__ import annotations

from pathlib import Path
from retrieval import Day9Retriever

# 10 mixed Tamil/English queries — update expected_source to match your PDF filenames in sample_docs/
TEST_QUERIES = [
    {"query": "How long do refresh tokens last?", "expected_source": "sample_docs/auth.md"},
    {"query": "அணுகல் டோக்கன்கள் எவ்வளவு நேரத்தில் காலாவதியாகும்?", "expected_source": "sample_docs/auth.md"},
    {"query": "How many requests per minute are allowed?", "expected_source": "sample_docs/rate_limits.md"},
    {"query": "வரம்பு மீறப்பட்டால் என்ன HTTP நிலை குறியீடு வரும்?", "expected_source": "sample_docs/rate_limits.md"},
    {"query": "What is the burst traffic limit and duration?", "expected_source": "sample_docs/rate_limits.md"},
    {"query": "பயனர் டோக்கன்களை HTTPS வழியாக அனுப்ப வேண்டுமா?", "expected_source": "sample_docs/auth.md"},
    {"query": "When do refresh tokens rotate?", "expected_source": "sample_docs/auth.md"},
    {"query": "நிலையான திட்டத்தில் ஒரு நிமிடத்திற்கு எத்தனை கோரிக்கைகள் அனுமதிக்கப்படுகின்றன?", "expected_source": "sample_docs/rate_limits.md"},
    {"query": "What happens after 10 seconds of burst traffic?", "expected_source": "sample_docs/rate_limits.md"},
    {"query": "பாதுகாப்பிற்காக access token எத்தனை நிமிடங்களில் முடியும்?", "expected_source": "sample_docs/auth.md"},
]


def compute_hit_rate_at_3(retriever: Day9Retriever, mode: str) -> tuple[int, float]:
    hits = 0
    for item in TEST_QUERIES:
        query = item["query"]
        expected = item["expected_source"]

        if mode == "baseline":
            results = retriever.search_baseline(query, top_k=3)
        elif mode == "hybrid":
            results = retriever.search_hybrid(query, top_k=3)
        elif mode == "hybrid_rerank":
            results = retriever.search_hybrid_rerank(query, top_k=3)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        retrieved_sources = {r["metadata"]["source"] for r in results}
        if expected in retrieved_sources:
            hits += 1

    return hits, hits / len(TEST_QUERIES)


def main() -> None:
    retriever = Day9Retriever(store_path=Path("store/chunks_sentence.json"))

    stages = [
        ("baseline", "Baseline (Dense Top-3)"),
        ("hybrid", "Hybrid (Dense + BM25 RRF)"),
        ("hybrid_rerank", "Hybrid + Cross-Encoder Reranking"),
    ]

    lines = [
        "# Day 9 Retrieval Benchmark (Hit Rate@3)",
        "",
        "Evaluated across **10 mixed Tamil/English queries**.",
        "",
        "| Retrieval Method | Hits@3 | Total Queries | Hit Rate@3 |",
        "| --- | --- | --- | --- |",
    ]

    for key, label in stages:
        hits, rate = compute_hit_rate_at_3(retriever, key)
        lines.append(f"| {label} | {hits} | {len(TEST_QUERIES)} | {rate:.2%} |")

    lines.extend(
        [
            "",
            "## Configuration & Blockers",
            "- Dense model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`",
            "- Keyword search: `BM25Okapi` (mixed Tamil + English regex tokenizer)",
            "- Fusion method: Reciprocal Rank Fusion (`k=60`)",
            "- Cross-encoder reranker: `BAAI/bge-reranker-v2-m3`",
            "- Blockers: None",
        ]
    )

    out_path = Path("benchmark.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
