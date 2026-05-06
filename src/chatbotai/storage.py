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


def _chunk_record(chunk: TextChunk) -> dict:
    return {
        "id": chunk.id,
        "text": chunk.text,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "token_count": chunk.token_count,
    }
