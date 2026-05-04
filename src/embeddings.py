"""Local Ollama embedding client.

This module intentionally uses local Ollama HTTP only.
No external embedding/LLM APIs are used.
"""

from __future__ import annotations

import requests

from src.config import EMBED_MODEL, OLLAMA_BASE_URL


def embed_text(text: str, model: str = EMBED_MODEL) -> list[float]:
    """Generate one embedding vector from local Ollama.

    Raises RuntimeError with clear setup hints when Ollama is unavailable
    or the embedding model is not present locally.
    """
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=90,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not reach local Ollama at "
            f"{OLLAMA_BASE_URL}. Start Ollama and try again."
        ) from exc

    if response.status_code >= 400:
        body = response.text.lower()
        if "model" in body and ("not found" in body or "missing" in body):
            raise RuntimeError(
                f"Ollama embedding model '{model}' is missing. "
                f"Run: ollama pull {model}"
            )
        raise RuntimeError(
            f"Ollama embedding request failed ({response.status_code}): {response.text}"
        )

    payload = response.json()
    embedding = payload.get("embedding")
    if not embedding:
        raise RuntimeError(
            "Ollama returned an invalid embedding response. "
            "Check Ollama logs and model health."
        )
    return embedding


def embed_texts(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    """Generate embeddings for multiple texts sequentially."""
    return [embed_text(text, model=model) for text in texts]
