"""Persistent ChromaDB vector store and SQLite document inventory registry."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

import chromadb

from app.models.schemas import ChunkRecord, DocumentRecord

logger = logging.getLogger(__name__)


class DocumentRegistry:
    """Thread-safe SQLite store tracking document inventory and lifecycle states."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    upload_time TEXT NOT NULL,
                    ingestion_state TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    stored_path TEXT NOT NULL,
                    error_details TEXT,
                    extraction_summary TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents(filename)"
            )
            conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
        summary_raw = row["extraction_summary"] or "{}"
        try:
            summary = json.loads(summary_raw)
        except json.JSONDecodeError:
            summary = {}
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            content_hash=row["content_hash"],
            file_size_bytes=row["file_size_bytes"],
            upload_time=row["upload_time"],
            ingestion_state=row["ingestion_state"],
            chunk_count=row["chunk_count"],
            version=row["version"],
            stored_path=row["stored_path"],
            error_details=row["error_details"],
            extraction_summary=summary,
        )

    def upsert_document(self, record: DocumentRecord) -> None:
        summary_json = json.dumps(record.extraction_summary or {})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, file_type, content_hash, file_size_bytes,
                    upload_time, ingestion_state, chunk_count, version, stored_path,
                    error_details, extraction_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename=excluded.filename,
                    file_type=excluded.file_type,
                    content_hash=excluded.content_hash,
                    file_size_bytes=excluded.file_size_bytes,
                    upload_time=excluded.upload_time,
                    ingestion_state=excluded.ingestion_state,
                    chunk_count=excluded.chunk_count,
                    version=excluded.version,
                    stored_path=excluded.stored_path,
                    error_details=excluded.error_details,
                    extraction_summary=excluded.extraction_summary
                """,
                (
                    record.document_id,
                    record.filename,
                    record.file_type,
                    record.content_hash,
                    record.file_size_bytes,
                    record.upload_time,
                    record.ingestion_state,
                    record.chunk_count,
                    record.version,
                    record.stored_path,
                    record.error_details,
                    summary_json,
                ),
            )
            conn.commit()

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY upload_time DESC"
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def find_indexed_by_hash(self, content_hash: str) -> list[DocumentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ? AND ingestion_state = 'indexed' ORDER BY version DESC",
                (content_hash,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def find_by_filename(self, filename: str) -> list[DocumentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE filename = ? ORDER BY version DESC",
                (filename,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_max_version_for_filename(self, filename: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(version) AS max_ver FROM documents WHERE filename = ?",
                (filename,),
            ).fetchone()
        return int(row["max_ver"]) if row and row["max_ver"] is not None else 0

    def delete_document(self, document_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            conn.commit()
            return cur.rowcount > 0


class ChromaVectorStore:
    """Persistent ChromaDB vector store wrapper."""

    def __init__(self, persist_dir: Path, collection_name: str = "rag_documents") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.Lock()

    def add_chunks(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        batch_size = 256
        with self._lock:
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embeds = embeddings[start : start + batch_size]
                self._collection.add(
                    ids=[c.chunk_id for c in batch_chunks],
                    documents=[c.text for c in batch_chunks],
                    metadatas=[c.metadata for c in batch_chunks],
                    embeddings=batch_embeds,
                )

    def delete_by_document_id(self, document_id: str) -> int:
        with self._lock:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(where={"document_id": document_id})
            return len(ids)

    @staticmethod
    def _build_where_clause(filters: dict[str, Any] | None) -> dict[str, Any] | None:
        if not filters:
            return None
        conditions = [{k: v} for k, v in filters.items() if v is not None and str(v).strip() != ""]
        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def query(
        self,
        *,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        where_clause = self._build_where_clause(filters)
        with self._lock:
            total = self._collection.count()
            if total == 0:
                return []

            if where_clause is not None:
                matched = self._collection.get(where=where_clause, include=[])
                available = len(matched.get("ids") or [])
                if available == 0:
                    return []
                n_results = min(top_k, available)
            else:
                n_results = min(top_k, total)

            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            # Cosine distance in Chroma is (1 - cosine_similarity)
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc_text,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "similarity": round(similarity, 4),
                }
            )
        return results

    def count_vectors(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def health_check(self) -> tuple[str, int]:
        try:
            count = self.count_vectors()
            return "ok", count
        except Exception as exc:
            logger.error("ChromaDB health check failed: %s", exc)
            return f"error: {exc}", 0
