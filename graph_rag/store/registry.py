"""SQLite-backed registry for sources, documents, and ingest metadata."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


class Registry:
    """SQLite registry tracking all ingested sources and documents.

    Tables:
      - sources: registered source names, paths, globs, last_ingested timestamps
      - documents: individual documents with their doc_ids, source, content hash
    """

    def __init__(self, registry_path: str):
        self._path = Path(registry_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS sources (
                name           TEXT PRIMARY KEY,
                path           TEXT NOT NULL,
                glob           TEXT NOT NULL DEFAULT '**/*',
                source_type    TEXT NOT NULL DEFAULT 'local',
                last_ingested  REAL,
                doc_count      INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id         TEXT PRIMARY KEY,
                source_name    TEXT NOT NULL,
                source_path    TEXT NOT NULL,
                doc_type       TEXT NOT NULL,
                title          TEXT,
                content_hash   TEXT NOT NULL,
                ingested_at    REAL NOT NULL,
                FOREIGN KEY (source_name) REFERENCES sources(name)
            );

            CREATE INDEX IF NOT EXISTS idx_documents_source
                ON documents(source_name);
        """)
        self._conn.commit()

    # -- Sources --

    def register_source(
        self, name: str, path: str, glob: str = "**/*", source_type: str = "local"
    ) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO sources (name, path, glob, source_type, last_ingested, doc_count)
               VALUES (?, ?, ?, ?, NULL, 0)
               ON CONFLICT(name) DO UPDATE SET
                   path=excluded.path, glob=excluded.glob, source_type=excluded.source_type""",
            (name, path, glob, source_type),
        )
        self._conn.commit()

    def update_source_ingested(self, name: str, doc_count: int) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE sources SET last_ingested = ?, doc_count = ? WHERE name = ?",
            (time.time(), doc_count, name),
        )
        self._conn.commit()

    def get_source(self, name: str) -> Optional[dict[str, Any]]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM sources WHERE name = ?", (name,))
        row = cur.fetchone()
        return dict(row) if row else None

    def list_sources(self) -> list[dict[str, Any]]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM sources ORDER BY name")
        return [dict(r) for r in cur.fetchall()]

    def delete_source(self, name: str) -> None:
        cur = self._conn.cursor()
        cur.execute("DELETE FROM documents WHERE source_name = ?", (name,))
        cur.execute("DELETE FROM sources WHERE name = ?", (name,))
        self._conn.commit()

    # -- Documents --

    def add_document(
        self,
        doc_id: str,
        source_name: str,
        source_path: str,
        doc_type: str,
        title: Optional[str],
        content_hash: str,
    ) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO documents (doc_id, source_name, source_path, doc_type, title, content_hash, ingested_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(doc_id) DO UPDATE SET
                   source_name=excluded.source_name,
                   source_path=excluded.source_path,
                   doc_type=excluded.doc_type,
                   title=excluded.title,
                   content_hash=excluded.content_hash,
                   ingested_at=excluded.ingested_at""",
            (doc_id, source_name, source_path, doc_type, title, content_hash, time.time()),
        )
        self._conn.commit()

    def get_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        row = cur.fetchone()
        return dict(row) if row else None

    def list_documents(self, source_name: Optional[str] = None) -> list[dict[str, Any]]:
        cur = self._conn.cursor()
        if source_name:
            cur.execute(
                "SELECT * FROM documents WHERE source_name = ? ORDER BY ingested_at DESC",
                (source_name,),
            )
        else:
            cur.execute("SELECT * FROM documents ORDER BY ingested_at DESC")
        return [dict(r) for r in cur.fetchall()]

    def delete_document(self, doc_id: str) -> None:
        cur = self._conn.cursor()
        cur.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self._conn.commit()

    def doc_count(self, source_name: Optional[str] = None) -> int:
        cur = self._conn.cursor()
        if source_name:
            cur.execute("SELECT COUNT(*) FROM documents WHERE source_name = ?", (source_name,))
        else:
            cur.execute("SELECT COUNT(*) FROM documents")
        return cur.fetchone()[0]

    def close(self) -> None:
        self._conn.close()
