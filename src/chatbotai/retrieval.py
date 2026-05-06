from __future__ import annotations

import math
from dataclasses import dataclass

from chatbotai.chunking import TextChunk
from chatbotai.embeddings import EmbeddedChunk, Embedder


@dataclass(frozen=True)
class SearchResult:
    chunk: TextChunk
    score: float
    embedding_model: str


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimensions")
    if not left:
        raise ValueError("Vectors must not be empty")

    dot_product = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot_product / (left_norm * right_norm)


def search_embeddings(
    query_embedding: list[float],
    embedded_chunks: list[EmbeddedChunk],
    *,
    top_k: int = 5,
) -> list[SearchResult]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    results = [
        SearchResult(
            chunk=embedded_chunk.chunk,
            score=cosine_similarity(query_embedding, embedded_chunk.embedding),
            embedding_model=embedded_chunk.embedding_model,
        )
        for embedded_chunk in embedded_chunks
    ]
    return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]


def search_text(
    query: str,
    embedded_chunks: list[EmbeddedChunk],
    embedder: Embedder,
    *,
    top_k: int = 5,
) -> list[SearchResult]:
    query_embeddings = embedder.embed_texts([query])
    if len(query_embeddings) != 1:
        raise ValueError("Embedder must return exactly one query embedding")
    query_embedding = query_embeddings[0]
    return search_embeddings(query_embedding, embedded_chunks, top_k=top_k)
