from chatbotai.chunking import TextChunk
from chatbotai.embeddings import embed_chunks


class FakeEmbedder:
    model = "fake-embedding-model"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]


def test_embed_chunks_batches_and_attaches_metadata() -> None:
    chunks = [
        TextChunk(
            id="chunk-00001",
            text="hello",
            page_start=1,
            page_end=1,
            token_count=1,
        ),
        TextChunk(
            id="chunk-00002",
            text="hello world",
            page_start=2,
            page_end=2,
            token_count=2,
        ),
    ]

    embedded = embed_chunks(chunks, FakeEmbedder(), batch_size=1)

    assert [item.embedding for item in embedded] == [[5.0, 1.0], [11.0, 1.0]]
    assert [item.embedding_model for item in embedded] == [
        "fake-embedding-model",
        "fake-embedding-model",
    ]
    assert embedded[0].to_record()["id"] == "chunk-00001"
