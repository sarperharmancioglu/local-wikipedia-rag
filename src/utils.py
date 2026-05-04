"""Small helper utilities used across modules."""

import hashlib
import re


def stable_chunk_id(entity_id: str, section: str, position: int) -> str:
    """Build stable chunk id from source metadata."""
    key = f"{entity_id}:{section}:{position}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def clean_text(text: str) -> str:
    """Normalize whitespace in free text."""
    return re.sub(r"\s+", " ", text or "").strip()
