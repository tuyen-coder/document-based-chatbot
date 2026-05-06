from chatbotai.chunking import TextChunk
from chatbotai.embeddings import EmbeddedChunk
from chatbotai.retrieval import cosine_similarity, search_embeddings, search_text


class FakeEmbedder:
    model = "fake-model"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        assert texts == ["refund policy"]
        return [[1.0, 0.0]]


def test_cosine_similarity_scores_identical_and_orthogonal_vectors() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_search_embeddings_returns_top_matches_in_score_order() -> None:
    chunks = [
        _embedded_chunk("chunk-1", "shipping details", [0.0, 1.0]),
        _embedded_chunk("chunk-2", "refund policy", [1.0, 0.0]),
        _embedded_chunk("chunk-3", "mixed policy", [0.5, 0.5]),
    ]

    results = search_embeddings([1.0, 0.0], chunks, top_k=2)

    assert [result.chunk.id for result in results] == ["chunk-2", "chunk-3"]
    assert results[0].score > results[1].score


def test_search_text_embeds_query_before_searching() -> None:
    chunks = [
        _embedded_chunk("chunk-1", "shipping details", [0.0, 1.0]),
        _embedded_chunk("chunk-2", "refund policy", [1.0, 0.0]),
    ]

    results = search_text("refund policy", chunks, FakeEmbedder(), top_k=1)

    assert results[0].chunk.id == "chunk-2"


def test_search_text_rejects_missing_query_embedding() -> None:
    class EmptyEmbedder:
        model = "empty-model"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return []

    try:
        search_text("refund policy", [], EmptyEmbedder())
    except ValueError as exc:
        assert "exactly one query embedding" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_search_embeddings_rejects_dimension_mismatch() -> None:
    chunks = [_embedded_chunk("chunk-1", "bad vector", [1.0, 0.0, 0.0])]

    try:
        search_embeddings([1.0, 0.0], chunks)
    except ValueError as exc:
        assert "same dimensions" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def _embedded_chunk(
    chunk_id: str,
    text: str,
    embedding: list[float],
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk=TextChunk(
            id=chunk_id,
            text=text,
            page_start=1,
            page_end=1,
            token_count=len(text.split()),
        ),
        embedding=embedding,
        embedding_model="fake-model",
    )
