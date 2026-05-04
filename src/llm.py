"""Local Ollama text generation for grounded answers."""

from __future__ import annotations

import requests

from src.config import GEN_MODEL, OLLAMA_BASE_URL


OLLAMA_NOT_RUNNING_MESSAGE = (
    "Ollama is not running. Please start Ollama and pull the required model."
)


def build_rag_prompt(question: str, context_chunks: list[dict]) -> str:
    """Build a strict context-grounded prompt for local generation."""
    context_lines = []
    for idx, chunk in enumerate(context_chunks, start=1):
        context_lines.append(
            (
                f"{idx}. [{chunk.get('entity_name', 'Unknown')} | "
                f"{chunk.get('entity_type', 'unknown')} | "
                f"{chunk.get('source_url', '')}]\n"
                f"{chunk.get('text', '')}"
            )
        )
    context_text = "\n\n".join(context_lines)

    # System-style instruction + user question + retrieved chunks + answer field.
    return (
        "System: You are a local Wikipedia RAG assistant. "
        "Use only the provided context. If the answer is not in the context, say I don't know.\n\n"
        f"User question:\n{question}\n\n"
        f"Retrieved context chunks:\n{context_text}\n\n"
        "Answer:"
    )


def generate_answer(
    question: str,
    context_chunks: list[dict],
    model: str = GEN_MODEL,
    timeout_seconds: int = 120,
) -> str:
    """Generate concise, context-grounded answer with local Ollama only."""
    if not context_chunks:
        return "I don't know."

    prompt = build_rag_prompt(question, context_chunks)
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
            },
            timeout=timeout_seconds,
        )
    except requests.RequestException:
        return OLLAMA_NOT_RUNNING_MESSAGE

    if response.status_code >= 400:
        body = response.text.lower()
        if response.status_code == 404 or ("model" in body and "not found" in body):
            return (
                f"Local model '{model}' is missing. "
                f"Run: ollama pull {model}"
            )
        return f"Ollama generation failed ({response.status_code})."

    text = response.json().get("response", "").strip()
    return text or "I don't know."
