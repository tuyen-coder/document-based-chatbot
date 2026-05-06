from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from chatbotai.chat import DEFAULT_CHAT_MODEL, OpenAIAnswerGenerator
from chatbotai.embeddings import DEFAULT_EMBEDDING_MODEL, OpenAIEmbedder
from chatbotai.retrieval import search_text
from chatbotai.storage import read_embeddings_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search embedded PDF chunks by semantic similarity."
    )
    parser.add_argument("embeddings", type=Path, help="Path to embeddings JSONL.")
    parser.add_argument("query", help="Question or search query.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of matching chunks to return.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Embedding model for the query.",
    )
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Generate an answer from the top matching chunks.",
    )
    parser.add_argument(
        "--chat-model",
        default=DEFAULT_CHAT_MODEL,
        help="Chat model used with --answer.",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()

    embedded_chunks = read_embeddings_jsonl(args.embeddings)
    embedder = OpenAIEmbedder(model=args.embedding_model)
    results = search_text(
        args.query,
        embedded_chunks,
        embedder,
        top_k=args.top_k,
    )

    if args.answer:
        answer = OpenAIAnswerGenerator(model=args.chat_model).answer(args.query, results)
        print(answer.answer)
        print()
        print("Sources:")

    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        pages = (
            f"page {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"pages {chunk.page_start}-{chunk.page_end}"
        )
        print(f"{index}. {chunk.id} ({pages}) score={result.score:.4f}")
        if not args.answer:
            print(chunk.text)
            print()


if __name__ == "__main__":
    main()
