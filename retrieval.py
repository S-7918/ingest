from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from ingest.pipeline import embed_texts


def tokenize_mixed(text: str) -> list[str]:
    # Keeps Tamil Unicode characters (\u0B80-\u0BFF) and English/numeric tokens intact
    return re.findall(r"[\u0B80-\u0BFF]+|[a-zA-Z0-9_]+", text.lower())


class Day9Retriever:
    def __init__(
        self,
        store_path: Path = Path("store/chunks_sentence.json"),
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
    ) -> None:
        self.records: list[dict] = json.loads(store_path.read_text(encoding="utf-8"))
        if not self.records:
            raise ValueError(f"No chunks found in {store_path}. Run ingest first.")

        self.texts = [r["text"] for r in self.records]
        self.doc_embeddings = np.asarray([r["embedding"] for r in self.records], dtype=np.float32)

        tokenized_corpus = [tokenize_mixed(t) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.reranker = CrossEncoder(reranker_model)

    def dense_search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_vec = embed_texts([query])[0]
        scores = self.doc_embeddings @ q_vec
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in ranked]

    def bm25_search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_tokens = tokenize_mixed(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in ranked]

    @staticmethod
    def rrf_fuse(
        dense_ranked: list[tuple[int, float]],
        bm25_ranked: list[tuple[int, float]],
        k: int = 60,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense_ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
        for rank, (idx, _) in enumerate(bm25_ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def rerank(self, query: str, candidate_indices: list[int], top_k: int = 3) -> list[tuple[int, float]]:
        if not candidate_indices:
            return []
        pairs = [(query, self.texts[idx]) for idx in candidate_indices]
        ce_scores = self.reranker.predict(pairs)
        rescored = sorted(
            zip(candidate_indices, [float(s) for s in ce_scores]),
            key=lambda x: x[1],
            reverse=True,
        )
        return rescored[:top_k]

    def search_baseline(self, query: str, top_k: int = 3) -> list[dict]:
        return [self.records[idx] for idx, _ in self.dense_search(query, top_k=top_k)]

    def search_hybrid(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict]:
        dense_hits = self.dense_search(query, top_k=10)
        bm25_hits = self.bm25_search(query, top_k=10)
        fused = self.rrf_fuse(dense_hits, bm25_hits, k=rrf_k, top_k=top_k)
        return [self.records[idx] for idx, _ in fused]

    def search_hybrid_rerank(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict]:
        dense_hits = self.dense_search(query, top_k=10)
        bm25_hits = self.bm25_search(query, top_k=10)
        fused = self.rrf_fuse(dense_hits, bm25_hits, k=rrf_k, top_k=10)
        candidates = [idx for idx, _ in fused]
        reranked = self.rerank(query, candidates, top_k=top_k)
        return [self.records[idx] for idx, _ in reranked]
