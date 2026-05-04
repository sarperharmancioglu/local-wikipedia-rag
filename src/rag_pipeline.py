"""End-to-end retrieval + generation pipeline for local RAG."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import MIN_SCORE
from src.llm import generate_answer
from src.retriever import Retriever


@dataclass
class RAGResult:
    """Pipeline output used by CLI and Streamlit."""

    answer: str
    intent: str
    matches: list[str]
    chunks: list[dict]


class RAGPipeline:
    """Clean RAG pipeline: retrieve context -> build prompt -> generate answer."""

    def __init__(self) -> None:
        self.retriever = Retriever()

    def answer_question(self, query: str, show_context: bool = False, top_k: int | None = None) -> dict:
        """Answer a user question with local RAG.

        Returns:
        - always: {"answer": str, "query_type": str, "detected_entities": list[str]}
        - when show_context=True: also includes "source_chunks"
        """
        if top_k is None:
            retrieval = self.retriever.retrieve(query)
        else:
            retrieval = self.retriever.retrieve(query, top_k=top_k)
        query_type = retrieval["query_type"]
        detected_entities = retrieval["detected_entities"]
        chunks = retrieval["chunks"]

        relevant_chunks = [chunk for chunk in chunks if float(chunk.get("score", 0.0)) >= MIN_SCORE]
        if not relevant_chunks:
            result = {
                "answer": "I don't know.",
                "query_type": query_type,
                "detected_entities": detected_entities,
            }
            if show_context:
                result["source_chunks"] = []
            return result

        answer = generate_answer(query, relevant_chunks)
        if not answer:
            answer = "I don't know."

        result = {
            "answer": answer,
            "query_type": query_type,
            "detected_entities": detected_entities,
        }
        if show_context:
            result["source_chunks"] = relevant_chunks
        return result

    def ask(self, query: str) -> RAGResult:
        """Backward-compatible wrapper used by app.py and cli.py."""
        output = self.answer_question(query, show_context=True)
        return RAGResult(
            answer=output["answer"],
            intent=output["query_type"],
            matches=output["detected_entities"],
            chunks=output.get("source_chunks", []),
        )
