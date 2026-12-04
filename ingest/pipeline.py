from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DENSE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_MODEL: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(DENSE_MODEL_NAME)
    return _MODEL


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict


def extract_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return path.read_text(encoding="utf-8")


def parse_documents(input_dir: Path) -> list[dict]:
    docs: list[dict] = []
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".txt"}:
            raw = extract_text_from_file(path)
            cleaned = re.sub(r"\s+", " ", raw).strip()
            if cleaned:
                docs.append({"source": path.as_posix(), "text": cleaned})
    return docs


def chunk_fixed(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        part = text[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        if start + chunk_size >= len(text):
            break
    return chunks


def chunk_sentence(text: str, max_chars: int = 350) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, strategy: str) -> list[str]:
    if strategy == "fixed":
        return chunk_fixed(text)
    if strategy == "sentence":
        return chunk_sentence(text)
    raise ValueError(f"Unsupported chunking strategy: {strategy}")


def embed_texts(texts: Iterable[str]) -> np.ndarray:
    items = list(texts)
    if not items:
        return np.zeros((0, 384), dtype=np.float32)
    model = get_embedder()
    vectors = model.encode(items, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def run_ingest(input_dir: Path, output_dir: Path, strategy: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    docs = parse_documents(input_dir)

    records: list[ChunkRecord] = []
    all_chunks: list[str] = []

    for doc in docs:
        pieces = chunk_text(doc["text"], strategy=strategy)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{Path(doc['source']).stem}_{strategy}_{idx}"
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    text=piece,
                    metadata={
                        "source": doc["source"],
                        "strategy": strategy,
                        "chunk_index": idx,
                        "char_len": len(piece),
                    },
                )
            )
            all_chunks.append(piece)

    embeddings = embed_texts(all_chunks)
    payload = [
        {**asdict(rec), "embedding": emb.tolist()}
        for rec, emb in zip(records, embeddings)
    ]

    out_file = output_dir / f"chunks_{strategy}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF/MD/TXT documents.")
    parser.add_argument("--input-dir", type=Path, default=Path("sample_docs"))
    parser.add_argument("--output-dir", type=Path, default=Path("store"))
    parser.add_argument("--strategy", choices=["fixed", "sentence"], default="sentence")
    args = parser.parse_args()

    out_file = run_ingest(args.input_dir, args.output_dir, args.strategy)
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
