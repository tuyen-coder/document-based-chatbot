from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from chatbotai.chunking import chunk_pages
from chatbotai.embeddings import DEFAULT_EMBEDDING_MODEL, OpenAIEmbedder, embed_chunks
from chatbotai.pdf import extract_pdf_text
from chatbotai.storage import write_chunks_jsonl, write_embeddings_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract, chunk, and embed a PDF for retrieval-based chat."
    )
    parser.add_argument("pdf", type=Path, help="Path to the PDF document.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/embeddings.jsonl"),
        help="Output JSONL file.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=900,
        help="Approximate words per chunk.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="Approximate words repeated between adjacent chunks.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of chunks sent in each embedding request.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Embedding model name.",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Only extract and chunk text; write chunks without embedding vectors.",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()

    pages = extract_pdf_text(args.pdf)
    chunks = chunk_pages(
        pages,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if args.no_embeddings:
        write_chunks_jsonl(chunks, args.out)
        print(f"Wrote {len(chunks)} chunks to {args.out}")
        return

    embedder = OpenAIEmbedder(model=args.model)
    embedded_chunks = embed_chunks(chunks, embedder, batch_size=args.batch_size)
    write_embeddings_jsonl(embedded_chunks, args.out)
    print(f"Wrote {len(embedded_chunks)} embedded chunks to {args.out}")


if __name__ == "__main__":
    main()
