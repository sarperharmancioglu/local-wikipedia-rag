"""Persistent Chroma vector storage for local Wikipedia RAG.

Design choice:
We use one vector store/collection and rely on metadata filtering
(`entity_type`, `entity_name`, etc.) instead of maintaining separate
stores for people and places. This keeps the system simpler and still
supports person/place/both retrieval paths with filters.
"""

from __future__ import annotations

from typing import Any

import chromadb

from src.config import CHROMA_DIR, TOP_K
from src.embeddings import embed_text, embed_texts


COLLECTION_NAME = "wiki_rag"


def _client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _collection() -> Any:
    return _client().get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_vector_store() -> None:
    """Delete and recreate the persistent Chroma collection."""
    client = _client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:  # noqa: BLE001
        pass
    client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks_to_vector_store(chunks: list[dict[str, Any]]) -> None:
    """Embed chunks and store them in Chroma with required metadata.

    Required per chunk input keys:
    - sqlite_chunk_id
    - chunk_text
    - entity_name
    - entity_type
    - wikipedia_url
    - chunk_index
    """
    if not chunks:
        return

    ids = [str(chunk["sqlite_chunk_id"]) for chunk in chunks]
    documents = [str(chunk["chunk_text"]) for chunk in chunks]
    embeddings = embed_texts(documents)
    metadatas = [
        {
            "entity_name": str(chunk["entity_name"]),
            "entity_type": str(chunk["entity_type"]),
            "wikipedia_url": str(chunk["wikipedia_url"]),
            "chunk_index": int(chunk["chunk_index"]),
            "sqlite_chunk_id": str(chunk["sqlite_chunk_id"]),
            # Optional helper field for stricter retrieval filtering.
            "entity_id": str(chunk.get("entity_id", "")),
        }
        for chunk in chunks
    ]

    _collection().upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def query_vector_store(
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Query the vector store by text and return normalized results."""
    query_embedding = embed_text(query)
    result = _collection().query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=filters,
        include=["documents", "metadatas", "distances"],
    )
    ids = result.get("ids", [[]])[0]
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]

    out: list[dict[str, Any]] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        score = 1.0 / (1.0 + float(dist))
        out.append(
            {
                "chunk_id": cid,
                "text": doc,
                "metadata": meta or {},
                "distance": float(dist),
                "score": score,
            }
        )
    return out


class VectorStore:
    """Backwards-compatible wrapper around module functions."""

    def __init__(self, collection_name: str = COLLECTION_NAME) -> None:  # noqa: ARG002
        pass

    def upsert(
        self,
        ids: list[str],  # noqa: ARG002
        docs: list[str],  # noqa: ARG002
        embeds: list[list[float]],  # noqa: ARG002
        metas: list[dict[str, Any]],  # noqa: ARG002
    ) -> None:
        """Legacy method kept for compatibility with older code paths."""
        chunks = []
        for idx, meta in enumerate(metas):
            chunks.append(
                {
                    "sqlite_chunk_id": ids[idx],
                    "chunk_text": docs[idx],
                    "entity_name": meta.get("entity_name", ""),
                    "entity_type": meta.get("entity_type", ""),
                    "wikipedia_url": meta.get("wikipedia_url", meta.get("source_url", "")),
                    "chunk_index": meta.get("chunk_index", idx),
                    "entity_id": meta.get("entity_id", ""),
                }
            )
        # If embeddings were precomputed upstream, use direct upsert to avoid re-embedding.
        _collection().upsert(
            ids=[str(chunk["sqlite_chunk_id"]) for chunk in chunks],
            documents=[str(chunk["chunk_text"]) for chunk in chunks],
            embeddings=embeds,
            metadatas=[
                {
                    "entity_name": str(chunk["entity_name"]),
                    "entity_type": str(chunk["entity_type"]),
                    "wikipedia_url": str(chunk["wikipedia_url"]),
                    "chunk_index": int(chunk["chunk_index"]),
                    "sqlite_chunk_id": str(chunk["sqlite_chunk_id"]),
                    "entity_id": str(chunk.get("entity_id", "")),
                }
                for chunk in chunks
            ],
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Legacy embedding-first query path used by existing retriever."""
        result = _collection().query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        out: list[dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            score = 1.0 / (1.0 + float(dist))
            out.append({"chunk_id": cid, "text": doc, "metadata": meta or {}, "distance": float(dist), "score": score})
        return out
