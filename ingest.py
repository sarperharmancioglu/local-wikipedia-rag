"""Build local SQLite + Chroma knowledge base from Wikipedia."""

import argparse
import logging

from src.chunker import chunk_document
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, ensure_dirs
from src.database import clear_database, init_db, insert_chunks, insert_document
from src.entities import ALL_ENTITIES
from src.utils import stable_chunk_id
from src.vector_store import add_chunks_to_vector_store, reset_vector_store
from src.wikipedia_fetcher import WikipediaFetcher


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    """Run full ingestion pipeline for all configured entities."""
    parser = argparse.ArgumentParser(description="Ingest Wikipedia entities into SQLite and Chroma.")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing SQLite data before ingestion.",
    )
    args = parser.parse_args()

    ensure_dirs()
    init_db()
    if args.clear:
        logger.info("Clearing SQLite tables before ingestion...")
        clear_database()
        logger.info("Resetting Chroma vector collection...")
        reset_vector_store()

    fetcher = WikipediaFetcher()

    total_entities = len(ALL_ENTITIES)
    success_count = 0
    failure_count = 0
    total_chunks = 0
    for idx, entity in enumerate(ALL_ENTITIES, start=1):
        logger.info("[%s/%s] Fetching: %s (%s)", idx, total_entities, entity.name, entity.type)
        try:
            doc = fetcher.fetch(entity)
            if doc is None:
                failure_count += 1
                logger.error("[%s/%s] Skipped '%s' due to fetch failure.", idx, total_entities, entity.name)
                continue
            logger.info("[%s/%s] Fetch complete for '%s'. Raw text length=%s", idx, total_entities, doc["name"], len(doc["raw_text"]))

            document_id = doc["entity_id"]
            insert_document(
                document_id,
                doc["name"],
                doc["entity_type"],
                doc["wikipedia_title"],
                doc["url"],
                doc["raw_text"],
            )
            logger.info("[%s/%s] SQLite document saved for '%s'.", idx, total_entities, doc["name"])

            chunk_rows = chunk_document(
                doc["summary"],
                doc["sections"],
                entity_name=doc["name"],
                entity_type=doc["entity_type"],
                wikipedia_url=doc["url"],
                chunk_size_words=CHUNK_SIZE,
                overlap_words=CHUNK_OVERLAP,
            )
            logger.info("[%s/%s] Chunking complete for '%s'. Chunk count=%s", idx, total_entities, doc["name"], len(chunk_rows))
            ids: list[str] = []
            sqlite_chunks: list[dict] = []
            vector_chunks: list[dict] = []
            for row in chunk_rows:
                section_name = str(row.get("section", "Unknown"))
                chunk_index = int(row["chunk_index"])
                chunk_text = str(row["text"])

                cid = stable_chunk_id(document_id, section_name, chunk_index)
                ids.append(cid)
                sqlite_chunks.append(
                    {
                        "id": cid,
                        "document_id": document_id,
                        "entity_name": row["entity_name"],
                        "entity_type": row["entity_type"],
                        "chunk_index": chunk_index,
                        "chunk_text": chunk_text,
                    }
                )
                vector_chunks.append(
                    {
                        "sqlite_chunk_id": cid,
                        "entity_name": row["entity_name"],
                        "entity_type": row["entity_type"],
                        "wikipedia_url": row["wikipedia_url"],
                        "chunk_index": chunk_index,
                        "chunk_text": chunk_text,
                        # Optional metadata for stronger entity filtering.
                        "entity_id": document_id,
                    }
                )

            insert_chunks(sqlite_chunks)
            logger.info("[%s/%s] SQLite chunks saved for '%s'.", idx, total_entities, doc["name"])
            if vector_chunks:
                logger.info("[%s/%s] Embedding + vector upsert started for '%s'...", idx, total_entities, doc["name"])
                add_chunks_to_vector_store(vector_chunks)
                logger.info("[%s/%s] Embedding + vector upsert finished for '%s'.", idx, total_entities, doc["name"])
            total_chunks += len(ids)
            success_count += 1
            logger.info(
                "[%s/%s] Indexed '%s' successfully (%s chunks).",
                idx,
                total_entities,
                doc["name"],
                len(ids),
            )
        except Exception as exc:  # noqa: BLE001
            failure_count += 1
            logger.exception("[%s/%s] Failed to ingest '%s': %s", idx, total_entities, entity.name, exc)
            continue

    logger.info("Ingestion complete.")
    logger.info("Entities total=%s, success=%s, failed=%s, chunks=%s", total_entities, success_count, failure_count, total_chunks)


if __name__ == "__main__":
    main()
