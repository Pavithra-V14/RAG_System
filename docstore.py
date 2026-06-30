"""
DocStore
========
Pinecone enforces a hard 40KB metadata limit per vector, and in practice you
want to keep metadata small for filtering performance. This module solves
that by keeping the FULL original content (raw text, table HTML, base64
images written to disk) in a local SQLite database keyed by `chunk_id`.

Only a small `chunk_id` reference plus lightweight, filterable metadata is
ever written into Pinecone. At query time we fetch full original content
from here using the ids returned by the vector search.

Swap SQLite for Postgres/DynamoDB/S3 in production by reimplementing this
class with the same interface — nothing else in the system needs to change.
"""
import base64
import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Optional

from config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    source_file     TEXT NOT NULL,
    chunk_type      TEXT NOT NULL,        -- text | table | image | mixed
    raw_text        TEXT,
    tables_json      TEXT,                -- JSON list of table HTML strings
    image_paths_json TEXT,                -- JSON list of file paths to saved images
    enhanced_content TEXT NOT NULL,        -- what was embedded (original text and/or gemini summary)
    page_numbers_json TEXT,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    source_file TEXT NOT NULL,
    num_chunks  INTEGER DEFAULT 0,
    status      TEXT DEFAULT 'processing', -- processing | completed | failed
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
"""

_lock = threading.Lock()


class DocStore:
    def __init__(self, db_path: str = settings.docstore_path, image_dir: str = settings.image_store_dir):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        os.makedirs(image_dir, exist_ok=True)
        self.db_path = db_path
        self.image_dir = image_dir
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Document lifecycle
    # ------------------------------------------------------------------
    def create_document(self, source_file: str) -> str:
        doc_id = str(uuid.uuid4())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO documents (doc_id, source_file, status, created_at, updated_at) "
                "VALUES (?, ?, 'processing', ?, ?)",
                (doc_id, source_file, time.time(), time.time()),
            )
        return doc_id

    def finalize_document(self, doc_id: str, num_chunks: int, status: str = "completed"):
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET num_chunks = ?, status = ?, updated_at = ? WHERE doc_id = ?",
                (num_chunks, status, time.time(), doc_id),
            )

    def list_documents(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Chunk persistence
    # ------------------------------------------------------------------
    def save_image(self, doc_id: str, chunk_index: int, image_index: int, image_base64: str) -> str:
        """Decode base64 image and persist to disk; return the file path."""
        path = os.path.join(self.image_dir, f"{doc_id}_{chunk_index}_{image_index}.jpg")
        with open(path, "wb") as f:
            f.write(base64.b64decode(image_base64))
        return path

    def save_chunk(
        self,
        doc_id: str,
        source_file: str,
        chunk_type: str,
        raw_text: str,
        tables: list[str],
        image_paths: list[str],
        enhanced_content: str,
        page_numbers: list[int],
    ) -> str:
        chunk_id = str(uuid.uuid4())
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO chunks
                (chunk_id, doc_id, source_file, chunk_type, raw_text, tables_json,
                 image_paths_json, enhanced_content, page_numbers_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    chunk_id,
                    doc_id,
                    source_file,
                    chunk_type,
                    raw_text,
                    json.dumps(tables, ensure_ascii=False),
                    json.dumps(image_paths, ensure_ascii=False),
                    enhanced_content,
                    json.dumps(page_numbers),
                    time.time(),
                ),
            )
        return chunk_id

    def get_chunk(self, chunk_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["tables"] = json.loads(d.pop("tables_json") or "[]")
            d["image_paths"] = json.loads(d.pop("image_paths_json") or "[]")
            d["page_numbers"] = json.loads(d.pop("page_numbers_json") or "[]")
            return d

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {cid: self.get_chunk(cid) for cid in chunk_ids if self.get_chunk(cid)}

    def delete_document(self, doc_id: str):
        with self._conn() as conn:
            rows = conn.execute("SELECT image_paths_json FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
            for r in rows:
                for p in json.loads(r["image_paths_json"] or "[]"):
                    if os.path.exists(p):
                        os.remove(p)
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))


docstore = DocStore()
