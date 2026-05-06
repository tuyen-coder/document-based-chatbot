from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from chatbotai.chunking import TextChunk
from chatbotai.embeddings import EmbeddedChunk


def write_chunks_jsonl(chunks: Iterable[TextChunk], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(_chunk_record(chunk), ensure_ascii=False) + "\n")


def write_embeddings_jsonl(
    embedded_chunks: Iterable[EmbeddedChunk], output_path: str | Path
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for embedded_chunk in embedded_chunks:
            file.write(json.dumps(embedded_chunk.to_record(), ensure_ascii=False) + "\n")


def read_embeddings_jsonl(input_path: str | Path) -> list[EmbeddedChunk]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path}")

    embedded_chunks: list[EmbeddedChunk] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = _load_embedding_record(line, path=path, line_number=line_number)
            embedded_chunks.append(record)
    return embedded_chunks


def _chunk_record(chunk: TextChunk) -> dict:
    return {
        "id": chunk.id,
        "text": chunk.text,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "token_count": chunk.token_count,
    }


def _load_embedding_record(
    line: str,
    *,
    path: Path,
    line_number: int,
) -> EmbeddedChunk:
    try:
        record = json.loads(line)
        chunk = TextChunk(
            id=str(record["id"]),
            text=str(record["text"]),
            page_start=int(record["page_start"]),
            page_end=int(record["page_end"]),
            token_count=int(record["token_count"]),
        )
        embedding = [float(value) for value in record["embedding"]]
        embedding_model = str(record["embedding_model"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid embedding record at {path}:{line_number}") from exc

    return EmbeddedChunk(
        chunk=chunk,
        embedding=embedding,
        embedding_model=embedding_model,
    )
