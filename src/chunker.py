"""Custom paragraph-first chunking for local Wikipedia RAG.

Chunking strategy:
- Split by paragraphs first to preserve natural article structure.
- Build chunks around 700-900 words (target ~800 by default).
- Add ~100 words overlap between neighboring chunks.

Why this works for homework RAG:
- Large enough to keep context (events, facts, dates in one chunk).
- Small enough for retrieval quality and local LLM prompt limits.
- Overlap reduces boundary information loss.
"""

from __future__ import annotations

import re
from typing import Iterable


WORD_REGEX = re.compile(r"\S+")


def _word_count(text: str) -> int:
    return len(WORD_REGEX.findall(text))


def _split_paragraph(text: str) -> list[str]:
    """Split one large paragraph into smaller sentence-like pieces."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]


def _build_text_chunks(
    text: str,
    min_words: int = 700,
    max_words: int = 900,
    overlap_words: int = 100,
) -> list[str]:
    """Build paragraph-first word chunks with overlap for large documents."""
    paras = _paragraphs(text)
    if not paras:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_word_count = 0

    for para in paras:
        para_words = _word_count(para)
        if para_words > max_words:
            # Very large paragraph: split into smaller sentence-like fragments.
            for sub in _split_paragraph(para):
                sub_words = _word_count(sub)
                if current_word_count + sub_words <= max_words:
                    current_parts.append(sub)
                    current_word_count += sub_words
                else:
                    if current_parts:
                        chunks.append("\n\n".join(current_parts).strip())
                    current_parts = [sub]
                    current_word_count = sub_words
            continue

        if current_word_count + para_words <= max_words:
            current_parts.append(para)
            current_word_count += para_words
        else:
            if current_parts:
                chunks.append("\n\n".join(current_parts).strip())
            current_parts = [para]
            current_word_count = para_words

            # If chunk is too small after rollover, keep adding from next paras naturally.
            if current_word_count < min_words:
                continue

    if current_parts:
        chunks.append("\n\n".join(current_parts).strip())

    if overlap_words <= 0 or len(chunks) <= 1:
        return chunks

    # Apply word overlap between neighboring chunks.
    overlapped = [chunks[0]]
    for idx in range(1, len(chunks)):
        prev_words = chunks[idx - 1].split()
        tail = " ".join(prev_words[-overlap_words:])
        merged = f"{tail}\n\n{chunks[idx]}".strip()
        overlapped.append(merged)
    return overlapped


def chunk_document(
    summary: str,
    sections: list[dict[str, str]],
    *,
    entity_name: str,
    entity_type: str,
    wikipedia_url: str,
    chunk_size_words: int = 800,
    overlap_words: int = 100,
) -> list[dict[str, str | int]]:
    """Create metadata-rich chunk records for one Wikipedia document."""
    min_words = max(1, chunk_size_words - 100)
    max_words = chunk_size_words + 100

    rows: list[dict[str, str | int]] = []
    sources: Iterable[tuple[str, str]] = [("Introduction", summary)] + [
        (s["heading"], s["text"]) for s in sections
    ]

    chunk_index = 0
    for section_name, section_text in sources:
        for chunk_text in _build_text_chunks(
            section_text,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        ):
            rows.append(
                {
                    "entity_name": entity_name,
                    "entity_type": entity_type,
                    "wikipedia_url": wikipedia_url,
                    "section": section_name,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                }
            )
            chunk_index += 1
    return rows


def demo_chunking_example() -> list[dict[str, str | int]]:
    """Small example for quickly testing the chunker behavior."""
    sample_text = (
        "Albert Einstein was a theoretical physicist who developed the theory of relativity. "
        "He was born in Ulm, in the German Empire.\n\n"
        "In 1905, he published four groundbreaking papers. These papers transformed physics.\n\n"
        "Einstein received the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect."
    )
    return chunk_document(
        summary=sample_text,
        sections=[],
        entity_name="Albert Einstein",
        entity_type="person",
        wikipedia_url="https://en.wikipedia.org/wiki/Albert_Einstein",
        chunk_size_words=120,
        overlap_words=20,
    )
