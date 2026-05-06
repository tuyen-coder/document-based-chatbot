from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

from chatbotai.chunking import TextChunk


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class Embedder(Protocol):
    model: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector for each input text."""


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: TextChunk
    embedding: list[float]
    embedding_model: str

    def to_record(self) -> dict:
        return {
            **asdict(self.chunk),
            "embedding_model": self.embedding_model,
            "embedding": self.embedding,
        }


class OpenAIEmbedder:
    def __init__(self, *, model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai to create embeddings: python -m pip install openai") from exc

        self.model = model
        self._client = OpenAI()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


def embed_chunks(
    chunks: list[TextChunk],
    embedder: Embedder,
    *,
    batch_size: int = 64,
) -> list[EmbeddedChunk]:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    embedded: list[EmbeddedChunk] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_texts([chunk.text for chunk in batch])
        if len(vectors) != len(batch):
            raise ValueError(
                f"Embedder returned {len(vectors)} vectors for {len(batch)} chunks"
            )

        embedded.extend(
            EmbeddedChunk(chunk=chunk, embedding=vector, embedding_model=embedder.model)
            for chunk, vector in zip(batch, vectors, strict=True)
        )

    return embedded
