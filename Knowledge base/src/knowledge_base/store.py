"""SQLite-backed document storage with simple substring search."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Self

from knowledge_base.models import Document


class DocumentStore:
    """Persist documents in a local SQLite database.

    The store owns its SQLite connection. Use it as a context manager or call
    :meth:`close` when finished. Search is case-insensitive substring matching.
    """

    def __init__(self, database: str | Path = "knowledge_base.sqlite3") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT,
                metadata TEXT NOT NULL DEFAULT '{}'
            )"""
        )
        self._connection.commit()

    def add(self, document: Document) -> Document:
        """Insert a document and return it with its assigned ID."""
        cursor = self._connection.execute(
            "INSERT INTO documents (title, content, source, metadata) VALUES (?, ?, ?, ?)",
            (
                document.title,
                document.content,
                document.source,
                json.dumps(document.metadata, ensure_ascii=False),
            ),
        )
        self._connection.commit()
        document.id = int(cursor.lastrowid)
        return document

    def get(self, document_id: int) -> Document | None:
        """Return a document by ID, or ``None`` if it does not exist."""
        row = self._connection.execute(
            "SELECT id, title, content, source, metadata FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        return self._to_document(row) if row else None

    def list_documents(self, *, limit: int = 100, offset: int = 0) -> list[Document]:
        """Return documents ordered by ID, with pagination."""
        if limit < 0 or offset < 0:
            raise ValueError("limit and offset must be non-negative")
        rows = self._connection.execute(
            "SELECT id, title, content, source, metadata FROM documents "
            "ORDER BY id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [self._to_document(row) for row in rows]

    def search(self, query: str, *, limit: int = 20) -> list[Document]:
        """Find documents containing the query in their title or content."""
        query = query.strip()
        if not query:
            return []
        if limit < 0:
            raise ValueError("limit must be non-negative")
        escaped_query = query.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        pattern = f"%{escaped_query}%"
        rows = self._connection.execute(
            "SELECT id, title, content, source, metadata FROM documents "
            "WHERE title LIKE ? ESCAPE '!' COLLATE NOCASE "
            "OR content LIKE ? ESCAPE '!' COLLATE NOCASE "
            "ORDER BY id LIMIT ?",
            (pattern, pattern, limit),
        ).fetchall()
        return [self._to_document(row) for row in rows]

    def delete(self, document_id: int) -> bool:
        """Delete a document; return whether a row was removed."""
        cursor = self._connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self._connection.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _to_document(row: sqlite3.Row) -> Document:
        return Document(
            id=int(row["id"]),
            title=row["title"],
            content=row["content"],
            source=row["source"],
            metadata=json.loads(row["metadata"]),
        )
