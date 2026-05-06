# ChatbotAI PDF Chatbot

This project builds a PDF-grounded chatbot pipeline:

1. PDF text extraction
2. Chunking extracted text into retrieval-sized passages
3. Embedding those chunks for later semantic search
4. Searching stored embeddings with cosine similarity
5. Generating answers from the top matching document chunks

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

## Search Embedded Chunks

```bash
chatbotai-search data/document_embeddings.jsonl "What does the document say about refunds?"
```

Useful options:

```bash
chatbotai-search data/document_embeddings.jsonl \
  "What does the document say about refunds?" \
  --top-k 3 \
  --embedding-model text-embedding-3-small
```

## Generate An Answer

```bash
chatbotai-search data/document_embeddings.jsonl \
  "What does the document say about refunds?" \
  --answer \
  --chat-model gpt-5-mini
```

The answer generator is instructed to answer only from the retrieved document context and to say when the answer is not present.
