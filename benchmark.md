# Day 9 Retrieval Benchmark (Hit Rate@3)

Evaluated across **10 mixed Tamil/English queries**.

| Retrieval Method | Hits@3 | Total Queries | Hit Rate@3 |
| --- | --- | --- | --- |
| Baseline (Dense Top-3) | 10 | 10 | 100.00% |
| Hybrid (Dense + BM25 RRF) | 10 | 10 | 100.00% |
| Hybrid + Cross-Encoder Reranking | 10 | 10 | 100.00% |

## Configuration & Blockers
- Dense model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Keyword search: `BM25Okapi` (mixed Tamil + English regex tokenizer)
- Fusion method: Reciprocal Rank Fusion (`k=60`)
- Cross-encoder reranker: `BAAI/bge-reranker-v2-m3`
- Blockers: None
