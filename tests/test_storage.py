from chatbotai.chunking import TextChunk
from chatbotai.embeddings import EmbeddedChunk
from chatbotai.storage import read_embeddings_jsonl, write_embeddings_jsonl


def test_read_embeddings_jsonl_round_trips_written_records(tmp_path) -> None:
    output_path = tmp_path / "embeddings.jsonl"
    embedded_chunk = EmbeddedChunk(
        chunk=TextChunk(
            id="chunk-00001",
            text="Document context",
            page_start=1,
            page_end=2,
            token_count=2,
        ),
        embedding=[0.25, 0.75],
        embedding_model="fake-model",
    )

    write_embeddings_jsonl([embedded_chunk], output_path)

    loaded = read_embeddings_jsonl(output_path)

    assert loaded == [embedded_chunk]


def test_read_embeddings_jsonl_reports_invalid_records(tmp_path) -> None:
    input_path = tmp_path / "bad.jsonl"
    input_path.write_text('{"id": "chunk-00001"}\n', encoding="utf-8")

    try:
        read_embeddings_jsonl(input_path)
    except ValueError as exc:
        assert "Invalid embedding record" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
