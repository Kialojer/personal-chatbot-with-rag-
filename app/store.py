"""Pluggable document & chunk vector storage (In-Memory default, optional Postgres)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from threading import RLock
from typing import Protocol
from uuid import UUID

from app.schemas import DocumentInfo


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    page: int
    text: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class Document:
    info: DocumentInfo
    chunks: tuple[Chunk, ...]


class DocumentStore(Protocol):
    backend_name: str

    def count(self) -> int: ...

    def save(self, document: Document, max_documents: int) -> bool: ...

    def list_infos(self) -> list[DocumentInfo]: ...

    def get(self, document_id: UUID) -> Document | None: ...

    def delete(self, document_id: UUID) -> bool: ...


class InMemoryDocumentStore:
    """Fast, zero-config in-memory workspace store."""

    backend_name = "in-memory"

    def __init__(self) -> None:
        self._documents: dict[UUID, Document] = {}
        self._lock = RLock()

    def count(self) -> int:
        with self._lock:
            return len(self._documents)

    def save(self, document: Document, max_documents: int) -> bool:
        with self._lock:
            if len(self._documents) >= max_documents:
                return False
            self._documents[document.info.document_id] = document
            return True

    def list_infos(self) -> list[DocumentInfo]:
        with self._lock:
            return [doc.info for doc in self._documents.values()]

    def get(self, document_id: UUID) -> Document | None:
        with self._lock:
            return self._documents.get(document_id)

    def delete(self, document_id: UUID) -> bool:
        with self._lock:
            return self._documents.pop(document_id, None) is not None


class PostgresDocumentStore:
    """Persistent PostgreSQL document & embedding store (auto-enabled via DATABASE_URL)."""

    backend_name = "postgres"

    def __init__(self, database_url: str) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for DATABASE_URL persistence. "
                "Install with: pip install 'psycopg[binary]'"
            ) from exc
        self._psycopg = psycopg
        self._database_url = database_url
        self._ensure_schema()

    def _connect(self):
        return self._psycopg.connect(self._database_url)

    def _ensure_schema(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    document_id TEXT NOT NULL REFERENCES rag_documents(document_id)
                        ON DELETE CASCADE,
                    chunk_id INTEGER NOT NULL,
                    page INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    PRIMARY KEY (document_id, chunk_id)
                );
                """
            )
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM rag_documents")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def save(self, document: Document, max_documents: int) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM rag_documents")
            row = cur.fetchone()
            if row and int(row[0]) >= max_documents:
                return False
            info = document.info
            cur.execute(
                """
                INSERT INTO rag_documents (document_id, filename, pages, chunks)
                VALUES (%s, %s, %s, %s)
                """,
                (str(info.document_id), info.filename, info.pages, info.chunks),
            )
            cur.executemany(
                """
                INSERT INTO rag_chunks (document_id, chunk_id, page, text, vector_json)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (
                        str(info.document_id),
                        chunk.chunk_id,
                        chunk.page,
                        chunk.text,
                        json.dumps(list(chunk.vector)),
                    )
                    for chunk in document.chunks
                ],
            )
            conn.commit()
            return True

    def list_infos(self) -> list[DocumentInfo]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, pages, chunks
                FROM rag_documents
                ORDER BY created_at DESC
                """
            )
            return [
                DocumentInfo(
                    document_id=UUID(row[0]),
                    filename=row[1],
                    pages=int(row[2]),
                    chunks=int(row[3]),
                )
                for row in cur.fetchall()
            ]

    def get(self, document_id: UUID) -> Document | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, pages, chunks
                FROM rag_documents
                WHERE document_id = %s
                """,
                (str(document_id),),
            )
            doc_row = cur.fetchone()
            if doc_row is None:
                return None
            info = DocumentInfo(
                document_id=UUID(doc_row[0]),
                filename=doc_row[1],
                pages=int(doc_row[2]),
                chunks=int(doc_row[3]),
            )
            cur.execute(
                """
                SELECT chunk_id, page, text, vector_json
                FROM rag_chunks
                WHERE document_id = %s
                ORDER BY chunk_id ASC
                """,
                (str(document_id),),
            )
            chunks = tuple(
                Chunk(
                    chunk_id=int(row[0]),
                    page=int(row[1]),
                    text=row[2],
                    vector=tuple(float(v) for v in json.loads(row[3])),
                )
                for row in cur.fetchall()
            )
            return Document(info=info, chunks=chunks)

    def delete(self, document_id: UUID) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM rag_documents WHERE document_id = %s", (str(document_id),))
            deleted = cur.rowcount > 0
            conn.commit()
            return deleted


def create_document_store(database_url: str) -> DocumentStore:
    """Create a PostgresDocumentStore if DATABASE_URL is configured, else InMemoryDocumentStore."""
    url = database_url.strip()
    if url:
        return PostgresDocumentStore(url)
    return InMemoryDocumentStore()
