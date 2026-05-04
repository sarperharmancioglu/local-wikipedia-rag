"""Quick demo ingestion for a small subset of entities.

This script is designed for fast classroom/demo runs.
It fetches only the Wikipedia summary (no section-by-section requests),
chunks it, stores everything in SQLite, and embeds only the first few
chunks per entity. The goal is to finish in a few minutes max.
"""

from __future__ import annotations

import logging
from urllib.parse import quote

import requests

from src.chunker import chunk_document
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, ensure_dirs
from src.database import clear_database, init_db, insert_chunks, insert_document
from src.embeddings import embed_text
from src.entities import ALL_ENTITIES
from src.utils import stable_chunk_id
from src.vector_store import VectorStore, reset_vector_store


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEMO_ENTITY_NAMES = [
    "Albert Einstein",
    "Marie Curie",
    "Nikola Tesla",
    "Eiffel Tower",
    "Hagia Sophia",
    "Statue of Liberty",
]
MAX_EMBED_CHUNKS_PER_ENTITY = 5
WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": (
        "LocalWikipediaRAGHomework/1.0 "
        "(student project; contact: https://github.com/example/local-wikipedia-rag)"
    )
}


def _select_demo_entities() -> list:
    selected = []
    for target_name in DEMO_ENTITY_NAMES:
        match = next((entity for entity in ALL_ENTITIES if entity.name == target_name), None)
        if match is None:
            logger.warning("Demo entity not found in registry: %s", target_name)
            continue
        selected.append(match)
    return selected


def _fetch_summary_only(wikipedia_title: str) -> tuple[str, str]:
    """Fast extract-only Wikipedia fetch (no section requests)."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": wikipedia_title,
    }
    logger.info("Requesting Wikipedia API for extract:%s", wikipedia_title)
    response = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=20)
    logger.info("Wikipedia status code: %s for %s", response.status_code, wikipedia_title)
    response.raise_for_status()
    data = response.json()
    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    title = page.get("title", wikipedia_title)
    extract = page.get("extract", "") or ""
    logger.info("Extract length: %s for %s", len(extract), wikipedia_title)
    return title, extract


def main() -> None:
    ensure_dirs()
    init_db()
    clear_database()
    reset_vector_store()

    store = VectorStore()
    entities = _select_demo_entities()

    logger.info("Quick demo ingestion started for %s entities.", len(entities))
    total_indexed_chunks = 0

    for idx, entity in enumerate(entities, start=1):
        try:
            logger.info("[%s/%s] Fetching entity: %s", idx, len(entities), entity.name)
            _, summary_text = _fetch_summary_only(entity.wikipedia_title)
            if not summary_text.strip():
                logger.error("[%s/%s] Empty extract, skipped: %s", idx, len(entities), entity.name)
                continue

            entity_id = entity.entity_id
            wikipedia_url = f"https://en.wikipedia.org/wiki/{quote(entity.wikipedia_title)}"

            insert_document(
                entity_id,
                entity.name,
                entity.type,
                entity.wikipedia_title,
                wikipedia_url,
                summary_text,
            )
            logger.info("[%s/%s] Saved document: %s", idx, len(entities), entity.name)

            chunk_rows = chunk_document(
                summary_text,
                [],
                entity_name=entity.name,
                entity_type=entity.type,
                wikipedia_url=wikipedia_url,
                chunk_size_words=CHUNK_SIZE,
                overlap_words=CHUNK_OVERLAP,
            )
            logger.info(
                "[%s/%s] Created chunks: %s (entity=%s)",
                idx,
                len(entities),
                len(chunk_rows),
                entity.name,
            )

            sqlite_chunks: list[dict] = []
            for row in chunk_rows:
                section_name = str(row.get("section", "Introduction"))
                chunk_index = int(row["chunk_index"])
                chunk_text = str(row["text"])
                cid = stable_chunk_id(entity_id, section_name, chunk_index)
                sqlite_chunks.append(
                    {
                        "id": cid,
                        "document_id": entity_id,
                        "entity_name": entity.name,
                        "entity_type": entity.type,
                        "chunk_index": chunk_index,
                        "chunk_text": chunk_text,
                    }
                )

            insert_chunks(sqlite_chunks)

            demo_chunks = sqlite_chunks[:MAX_EMBED_CHUNKS_PER_ENTITY]
            vector_ids: list[str] = []
            vector_docs: list[str] = []
            vector_embeds: list[list[float]] = []
            vector_metas: list[dict] = []

            for j, chunk in enumerate(demo_chunks, start=1):
                logger.info(
                    "[%s/%s] Embedding chunk %s/%s for %s",
                    idx,
                    len(entities),
                    j,
                    len(demo_chunks),
                    chunk["entity_name"],
                )
                emb = embed_text(chunk["chunk_text"])
                vector_ids.append(chunk["id"])
                vector_docs.append(chunk["chunk_text"])
                vector_embeds.append(emb)
                vector_metas.append(
                    {
                        "entity_name": chunk["entity_name"],
                        "entity_type": chunk["entity_type"],
                        "wikipedia_url": wikipedia_url,
                        "chunk_index": chunk["chunk_index"],
                        "sqlite_chunk_id": chunk["id"],
                        "entity_id": entity_id,
                    }
                )

            if vector_ids:
                store.upsert(vector_ids, vector_docs, vector_embeds, vector_metas)
                logger.info(
                    "[%s/%s] Added to Chroma: %s vectors for %s",
                    idx,
                    len(entities),
                    len(vector_ids),
                    entity.name,
                )
                total_indexed_chunks += len(vector_ids)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s/%s] Error while processing %s: %s", idx, len(entities), entity.name, exc)
            continue

    logger.info("Quick demo ingestion complete. Total embedded vectors: %s", total_indexed_chunks)
    logger.info("Now run: python cli.py")


if __name__ == "__main__":
    main()
