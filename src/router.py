"""Simple explainable query router: person/place/both/unknown."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.entities import ALL_ENTITIES


PERSON_KEYWORDS = {
    "who",
    "born",
    "died",
    "scientist",
    "artist",
    "writer",
    "footballer",
    "singer",
    "inventor",
    "discovered",
}
PLACE_KEYWORDS = {
    "where",
    "located",
    "built",
    "landmark",
    "monument",
    "mountain",
    "tower",
    "city",
    "country",
}
COMPARISON_CUES = {"compare", "comparison", "versus", "vs", "between", "difference", "better"}


@dataclass
class RouteResult:
    """Intent classification result used by retrieval."""

    query_type: str
    detected_entities: list[str]
    detected_entity_ids: list[str]
    metadata_filter: dict[str, Any] | None

    @property
    def kind(self) -> str:
        """Backward-compatible alias for older code paths."""
        return self.query_type

    @property
    def entity_ids(self) -> list[str]:
        """Backward-compatible alias for older code paths."""
        return self.detected_entity_ids


def route_query(query: str) -> RouteResult:
    """Classify a query with simple rule-based logic.

    Rules:
    1) known person names => person
    2) known place names => place
    3) both person and place names => both
    4) keyword hints when names are missing
    5) comparison cues + >=2 detected entities => both
    """
    q = _normalize(query)
    matched_ids: list[str] = []
    matched_names: list[str] = []
    seen_types: set[str] = set()

    for entity in ALL_ENTITIES:
        candidate_terms = [entity.name] + entity.aliases
        if any(_has_term(q, _normalize(term)) for term in candidate_terms):
            matched_ids.append(entity.entity_id)
            matched_names.append(entity.name)
            seen_types.add(entity.type)

    matched_ids = _dedupe_keep_order(matched_ids)
    matched_names = _dedupe_keep_order(matched_names)
    has_comparison_cue = any(_has_term(q, cue) for cue in COMPARISON_CUES)

    if has_comparison_cue and len(matched_ids) >= 2:
        query_type = "both"
    elif seen_types == {"person", "place"}:
        query_type = "both"
    elif seen_types == {"person"}:
        query_type = "person"
    elif seen_types == {"place"}:
        query_type = "place"
    else:
        person_hits = sum(1 for kw in PERSON_KEYWORDS if _has_term(q, kw))
        place_hits = sum(1 for kw in PLACE_KEYWORDS if _has_term(q, kw))
        if person_hits > place_hits and person_hits > 0:
            query_type = "person"
        elif place_hits > person_hits and place_hits > 0:
            query_type = "place"
        elif person_hits > 0 and place_hits > 0:
            query_type = "both"
        else:
            query_type = "unknown"

    metadata_filter = _build_metadata_filter(query_type=query_type, detected_entity_ids=matched_ids)
    return RouteResult(
        query_type=query_type,
        detected_entities=matched_names,
        detected_entity_ids=matched_ids,
        metadata_filter=metadata_filter,
    )


def _normalize(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _has_term(text: str, term: str) -> bool:
    if not term:
        return False
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _build_metadata_filter(query_type: str, detected_entity_ids: list[str]) -> dict[str, Any] | None:
    if detected_entity_ids:
        return {"entity_id": {"$in": detected_entity_ids}}
    if query_type in {"person", "place"}:
        return {"entity_type": query_type}
    return None
