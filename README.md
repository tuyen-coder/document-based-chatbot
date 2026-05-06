# ChatbotAI PDF Ingestion

This project currently builds the first three pieces of a PDF-grounded chatbot:

1. PDF text extraction
2. Chunking extracted text into retrieval-sized passages
3. Embedding those chunks for later semantic search

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Create a `.env` file or export `OPENAI_API_KEY` before running embeddings.

## Ingest a PDF

```bash
chatbotai-ingest path/to/document.pdf --out data/document_embeddings.jsonl
```

The output is JSONL: one embedded chunk per line, including the chunk text, source page metadata, embedding model, and embedding vector.

Useful options:

```bash
chatbotai-ingest path/to/document.pdf \
  --out data/document_embeddings.jsonl \
  --chunk-size 900 \
  --chunk-overlap 150 \
  --batch-size 64 \
  --model text-embedding-3-small
```

For a quick pipeline check without calling the embedding API:

```bash
chatbotai-ingest path/to/document.pdf --out data/chunks.jsonl --no-embeddings
```

## Next Step

The next layer should load the JSONL file, compute similarity between a user question embedding and stored chunk embeddings, then pass the top matching chunks into a chat model as context.
