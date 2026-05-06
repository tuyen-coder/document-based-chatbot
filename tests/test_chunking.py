from chatbotai.chunking import chunk_pages
from chatbotai.pdf import PageText


def test_chunk_pages_preserves_overlap_and_page_range() -> None:
    pages = [
        PageText(page_number=1, text="one two three four five"),
        PageText(page_number=2, text="six seven eight nine ten"),
    ]

    chunks = chunk_pages(pages, chunk_size=4, chunk_overlap=1)

    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "four five six seven",
        "seven eight nine ten",
    ]
    assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [
        (1, 1),
        (1, 2),
        (2, 2),
    ]


def test_chunk_pages_rejects_invalid_overlap() -> None:
    pages = [PageText(page_number=1, text="one two")]

    try:
        chunk_pages(pages, chunk_size=10, chunk_overlap=10)
    except ValueError as exc:
        assert "smaller than chunk_size" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
