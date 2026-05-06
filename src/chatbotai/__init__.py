"""PDF ingestion pipeline for context-grounded chatbots."""

from chatbotai.chat import Answer, OpenAIAnswerGenerator
from chatbotai.chunking import TextChunk, chunk_pages
from chatbotai.embeddings import EmbeddedChunk, OpenAIEmbedder, embed_chunks
from chatbotai.pdf import PageText, extract_pdf_text
from chatbotai.retrieval import (
    SearchResult,
    cosine_similarity,
    search_embeddings,
    search_text,
)
from chatbotai.storage import read_embeddings_jsonl

__all__ = [
    "Answer",
    "EmbeddedChunk",
    "OpenAIAnswerGenerator",
    "OpenAIEmbedder",
    "PageText",
    "SearchResult",
    "TextChunk",
    "chunk_pages",
    "cosine_similarity",
    "embed_chunks",
    "extract_pdf_text",
    "read_embeddings_jsonl",
    "search_embeddings",
    "search_text",
]
