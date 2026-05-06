from __future__ import annotations

from dataclasses import dataclass

from chatbotai.pdf import PageText


@dataclass(frozen=True)
class TextChunk:
    id: str
    text: str
    page_start: int
    page_end: int
    token_count: int


@dataclass(frozen=True)
class _Token:
    text: str
    page_number: int


def chunk_pages(
    pages: list[PageText],
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split page text into overlapping word-token chunks with page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    tokens = _tokenize_pages(pages)
    if not tokens:
        return []

    chunks: list[TextChunk] = []
    start = 0
    chunk_number = 1
    step = chunk_size - chunk_overlap

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        window = tokens[start:end]
        chunk_text = " ".join(token.text for token in window)
        page_numbers = [token.page_number for token in window]

        chunks.append(
            TextChunk(
                id=f"chunk-{chunk_number:05d}",
                text=chunk_text,
                page_start=min(page_numbers),
                page_end=max(page_numbers),
                token_count=len(window),
            )
        )

        if end == len(tokens):
            break
        start += step
        chunk_number += 1

    return chunks


def _tokenize_pages(pages: list[PageText]) -> list[_Token]:
    tokens: list[_Token] = []
    for page in pages:
        for word in page.text.split():
            tokens.append(_Token(text=word, page_number=page.page_number))
    return tokens
