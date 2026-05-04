"""Retriever module: route query, filter metadata, fetch top-k chunks."""

from __future__ import annotations

import logging
import re
import sqlite3

from src.config import SQLITE_PATH, TOP_K
from src.entities import ALL_ENTITIES
from src.router import route_query
from src.vector_store import query_vector_store


logger = logging.getLogger(__name__)


class Retriever:
    """Simple retrieval orchestrator using router + Chroma."""

    def retrieve(self, query: str, top_k: int = TOP_K) -> dict:
        """Retrieve top-k chunks and normalized metadata for a query."""
        route = route_query(query)
        raw_hits = query_vector_store(
            query=query,
            filters=route.metadata_filter,
            top_k=top_k,
        )

        chunks = self._normalize_chroma_hits(raw_hits)
        if not chunks or all(not str(chunk.get("text", "")).strip() for chunk in chunks):
            logger.info("Chroma returned no results, using SQLite fallback")
            chunks = self._sqlite_fallback(query=query, top_k=top_k)
            logger.info("SQLite fallback returned %s chunks", len(chunks))

        return {
            "query_type": route.query_type,
            "detected_entities": route.detected_entities,
            "metadata_filter": route.metadata_filter,
            "chunks": chunks,
        }

    @staticmethod
    def _normalize_chroma_hits(raw_hits: list[dict]) -> list[dict]:
        chunks: list[dict] = []
        for hit in raw_hits:
            metadata = hit.get("metadata", {}) or {}
            chunk = {
                "text": hit.get("text", ""),
                "entity_name": metadata.get("entity_name", "Unknown"),
                "entity_type": metadata.get("entity_type", "unknown"),
                "source_url": metadata.get("wikipedia_url", ""),
                "chunk_index": metadata.get("chunk_index", -1),
                "sqlite_chunk_id": metadata.get("sqlite_chunk_id", hit.get("chunk_id", "")),
                "score": hit.get("score", 0.0),
                # Keep legacy nested metadata for existing UI code.
                "metadata": metadata,
            }
            chunks.append(chunk)
        return chunks

    def _sqlite_fallback(self, query: str, top_k: int) -> list[dict]:
        matched_entities = self._detect_entities_in_query(query)
        with sqlite3.connect(SQLITE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            if matched_entities:
                placeholders = ",".join(["?"] * len(matched_entities))
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.entity_name, c.entity_type, c.chunk_index, c.chunk_text, d.wikipedia_url
                    FROM chunks c
                    LEFT JOIN documents d ON d.id = c.document_id
                    WHERE c.entity_name IN ({placeholders})
                    ORDER BY c.chunk_index
                    LIMIT ?
                    """,
                    (*matched_entities, top_k),
                ).fetchall()
            else:
                keywords = self._extract_keywords(query)
                if not keywords:
                    return []
                where_clause = " OR ".join(["LOWER(c.chunk_text) LIKE ?"] * len(keywords))
                params = tuple([f"%{keyword.lower()}%" for keyword in keywords] + [top_k])
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.entity_name, c.entity_type, c.chunk_index, c.chunk_text, d.wikipedia_url
                    FROM chunks c
                    LEFT JOIN documents d ON d.id = c.document_id
                    WHERE {where_clause}
                    ORDER BY c.chunk_index
                    LIMIT ?
                    """,
                    params,
                ).fetchall()

        chunks: list[dict] = []
        for row in rows:
            chunks.append(
                {
                    "text": row["chunk_text"],
                    "entity_name": row["entity_name"],
                    "entity_type": row["entity_type"],
                    "source_url": row["wikipedia_url"] or "",
                    "chunk_index": row["chunk_index"],
                    "sqlite_chunk_id": row["id"],
                    # Keep score high so pipeline can use fallback chunks.
                    "score": 1.0,
                    "metadata": {
                        "entity_name": row["entity_name"],
                        "entity_type": row["entity_type"],
                        "wikipedia_url": row["wikipedia_url"] or "",
                        "chunk_index": row["chunk_index"],
                        "sqlite_chunk_id": row["id"],
                    },
                }
            )
        return chunks

    @staticmethod
    def _detect_entities_in_query(query: str) -> list[str]:
        normalized_query = Retriever._normalize(query)
        detected: list[str] = []
        seen = set()
        for entity in ALL_ENTITIES:
            terms = [entity.name] + entity.aliases
            if any(Retriever._contains_term(normalized_query, Retriever._normalize(term)) for term in terms):
                if entity.name not in seen:
                    detected.append(entity.name)
                    seen.add(entity.name)
        return detected

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        words = re.findall(r"[a-zA-Z0-9]+", query.lower())
        stop_words = {
            "who",
            "what",
            "where",
            "when",
            "why",
            "how",
            "is",
            "are",
            "was",
            "were",
            "the",
            "and",
            "for",
            "about",
            "with",
            "from",
            "that",
        }
        return [word for word in words if len(word) >= 4 and word not in stop_words][:6]

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())).strip()

    @staticmethod
    def _contains_term(text: str, term: str) -> bool:
        if not text or not term:
            return False
        return re.search(rf"\b{re.escape(term)}\b", text) is not None
