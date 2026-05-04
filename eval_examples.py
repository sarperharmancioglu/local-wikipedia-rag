"""Run demo evaluation queries for the Local Wikipedia RAG Assistant."""

from __future__ import annotations

from src.config import ensure_dirs
from src.rag_pipeline import RAGPipeline


EVAL_QUERIES = {
    "People": [
        "Who was Albert Einstein and what is he known for?",
        "What did Marie Curie discover?",
        "Why is Nikola Tesla famous?",
        "Compare Lionel Messi and Cristiano Ronaldo.",
        "What is Frida Kahlo known for?",
    ],
    "Places": [
        "Where is the Eiffel Tower located?",
        "Why is the Great Wall of China important?",
        "What is Machu Picchu?",
        "What was the Colosseum used for?",
        "Where is Mount Everest?",
    ],
    "Mixed": [
        "Which famous place is located in Turkey?",
        "Which person is associated with electricity?",
        "Compare Albert Einstein and Nikola Tesla.",
        "Compare the Eiffel Tower and the Statue of Liberty.",
    ],
    "Failure cases": [
        "Who is the president of Mars?",
        "Tell me about a random unknown person John Doe.",
    ],
}


def _distinct_retrieved_entity_names(source_chunks: list[dict]) -> list[str]:
    names: list[str] = []
    seen = set()
    for chunk in source_chunks:
        name = str(chunk.get("entity_name", "")).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def run_evaluation_examples() -> None:
    """Execute example homework queries and print compact results."""
    ensure_dirs()
    pipeline = RAGPipeline()

    print("Local Wikipedia RAG - Example Evaluation")
    print("=" * 48)

    for group_name, queries in EVAL_QUERIES.items():
        print(f"\n## {group_name}")
        for query in queries:
            try:
                result = pipeline.answer_question(query, show_context=True)
                retrieved_entities = _distinct_retrieved_entity_names(result.get("source_chunks", []))

                print("\n---")
                print(f"query: {query}")
                print(f"detected query type: {result.get('query_type', 'unknown')}")
                print(
                    "retrieved entity names: "
                    + (", ".join(retrieved_entities) if retrieved_entities else "None")
                )
                answer_text = result.get("answer", "I don't know.")
                print(f"answer: {answer_text}")
            except Exception as exc:  # noqa: BLE001
                print("\n---")
                print(f"query: {query}")
                print("detected query type: error")
                print("retrieved entity names: None")
                print(f"answer: ERROR - {exc}")


if __name__ == "__main__":
    run_evaluation_examples()
