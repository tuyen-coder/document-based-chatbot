from __future__ import annotations

from dataclasses import dataclass

from chatbotai.retrieval import SearchResult


DEFAULT_CHAT_MODEL = "gpt-5-mini"


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    model: str
    sources: list[SearchResult]


class OpenAIAnswerGenerator:
    def __init__(self, *, model: str = DEFAULT_CHAT_MODEL) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai to generate answers: python -m pip install openai") from exc

        self.model = model
        self._client = OpenAI()

    def answer(self, question: str, sources: list[SearchResult]) -> Answer:
        context = format_sources(sources)
        response = self._client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "Answer only from the provided document context. "
                        "If the context does not contain the answer, say you do not know. "
                        "Cite chunk ids and pages when useful."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Document context:\n{context}"
                    ),
                },
            ],
        )
        return Answer(
            question=question,
            answer=response.output_text.strip(),
            model=self.model,
            sources=sources,
        )


def format_sources(sources: list[SearchResult]) -> str:
    if not sources:
        return "No matching document context was found."

    blocks = []
    for source in sources:
        chunk = source.chunk
        pages = (
            f"page {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"pages {chunk.page_start}-{chunk.page_end}"
        )
        blocks.append(
            f"[{chunk.id}] {pages}, score={source.score:.4f}\n{chunk.text}"
        )
    return "\n\n".join(blocks)
