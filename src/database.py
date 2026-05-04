"""SQLite storage for documents and chunks metadata."""

from __future__ import annotations

import sqlite3
from typing import Any

from src.config import SQLITE_PATH


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create local SQLite tables if they do not exist."""
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                wikipedia_title TEXT NOT NULL,
                wikipedia_url TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(document_id) REFERENCES documents(id)
            );
            """
        )
        conn.commit()


def insert_document(
    doc_id: str,
    entity_name: str,
    entity_type: str,
    wikipedia_title: str,
    wikipedia_url: str,
    raw_text: str,
) -> None:
    """Insert or replace one document record."""
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO documents(
                id,
                entity_name,
                entity_type,
                wikipedia_title,
                wikipedia_url,
                raw_text,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP);
            """,
            (doc_id, entity_name, entity_type, wikipedia_title, wikipedia_url, raw_text),
        )
        conn.commit()


def insert_chunks(chunks: list[dict[str, Any]]) -> None:
    """Insert or replace chunk rows.

    Expected keys per chunk:
    - id
    - document_id
    - entity_name
    - entity_type
    - chunk_index
    - chunk_text
    """
    if not chunks:
        return

    rows = [
        (
            chunk["id"],
            chunk["document_id"],
            chunk["entity_name"],
            chunk["entity_type"],
            int(chunk["chunk_index"]),
            chunk["chunk_text"],
        )
        for chunk in chunks
    ]
    with _connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO chunks(
                id,
                document_id,
                entity_name,
                entity_type,
                chunk_index,
                chunk_text,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP);
            """,
            rows,
        )
        conn.commit()


def get_all_chunks() -> list[dict[str, Any]]:
    """Return all chunks from SQLite."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, document_id, entity_name, entity_type, chunk_index, chunk_text, created_at
            FROM chunks
            ORDER BY document_id, chunk_index;
            """
        ).fetchall()
    return [dict(row) for row in rows]


def clear_database() -> None:
    """Remove old rows so ingestion can run from a clean state."""
    with _connect() as conn:
        conn.execute("DELETE FROM chunks;")
        conn.execute("DELETE FROM documents;")
        conn.commit()
