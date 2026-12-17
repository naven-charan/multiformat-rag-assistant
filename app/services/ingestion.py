"""Document ingestion orchestrator: validation, hashing, duplicate policy, extraction, and indexing."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from app.config import Settings
from app.models.schemas import DeleteResponse, DocumentRecord, ExtractionResult, UploadResponse
from app.services.chunking import chunk_segments
from app.services.embeddings import EmbeddingProvider
from app.services.extract_csv import extract_csv
from app.services.extract_docx import extract_docx
from app.services.extract_image import extract_image
from app.services.extract_pdf import extract_pdf
from app.services.extract_text import extract_text
from app.services.vector_store import ChromaVectorStore, DocumentRegistry

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".csv": "csv",
    ".png": "png",
    ".jpg": "jpg",
    ".jpeg": "jpg",
    ".tif": "tiff",
    ".tiff": "tiff",
}


class IngestionError(Exception):
    """Base error for upload and ingestion failures."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class DocumentNotFoundError(IngestionError):
    """Raised when a document ID does not exist in inventory."""

    def __init__(self, document_id: str) -> None:
        super().__init__(f"Document '{document_id}' was not found.", status_code=404)


class IngestionService:
    """Orchestrates document validation, duplicate handling, extraction, chunking, and vector indexing."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: DocumentRegistry,
        vector_store: ChromaVectorStore,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        name = Path(filename or "upload").name.strip()
        return name or "upload"

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _route_extractor(self, file_path: Path, *, file_type: str, filename: str) -> ExtractionResult:
        if file_type == "pdf":
            return extract_pdf(
                file_path,
                source_filename=filename,
                min_text_chars=self.settings.min_pdf_text_chars,
                ocr_preprocess=self.settings.ocr_preprocess,
                tesseract_cmd=self.settings.tesseract_cmd,
            )
        if file_type == "docx":
            return extract_docx(file_path, source_filename=filename)
        if file_type == "txt":
            return extract_text(file_path, source_filename=filename)
        if file_type == "csv":
            return extract_csv(file_path, source_filename=filename)
        if file_type in ("png", "jpg", "tiff"):
            return extract_image(
                file_path,
                source_filename=filename,
                preprocess=self.settings.ocr_preprocess,
                tesseract_cmd=self.settings.tesseract_cmd,
            )
        raise IngestionError(f"Unsupported file type '{file_type}'.", status_code=400)

    def _delete_record_and_assets(self, doc: DocumentRecord) -> tuple[int, bool]:
        deleted_vectors = self.vector_store.delete_by_document_id(doc.document_id)
        deleted_file = False
        stored = Path(doc.stored_path)
        if stored.exists() and stored.is_file():
            stored.unlink()
            deleted_file = True
        self.registry.delete_document(doc.document_id)
        return deleted_vectors, deleted_file

    def ingest_bytes(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        duplicate_policy: Literal["skip", "replace", "version"] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> UploadResponse:
        """Validate, deduplicate, extract, chunk, embed, and store a document."""
        t_start = time.perf_counter()
        safe_name = self._sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            allowed_list = ", ".join(sorted(ALLOWED_EXTENSIONS.keys()))
            raise IngestionError(
                f"Unsupported file extension '{ext or '(none)'}' for '{safe_name}'. "
                f"Allowed formats: {allowed_list}.",
                status_code=400,
            )

        file_type = ALLOWED_EXTENSIONS[ext]
        if not file_bytes:
            raise IngestionError(f"Uploaded file '{safe_name}' is empty (0 bytes).", status_code=400)

        max_bytes = self.settings.max_file_size_mb * 1024 * 1024
        if len(file_bytes) > max_bytes:
            raise IngestionError(
                f"File '{safe_name}' ({len(file_bytes) / (1024 * 1024):.2f} MB) exceeds "
                f"maximum allowed size of {self.settings.max_file_size_mb} MB.",
                status_code=413,
            )

        policy = duplicate_policy or self.settings.duplicate_policy
        content_hash = self._sha256(file_bytes)
        logger.info(
            "Ingestion started: filename='%s', type=%s, bytes=%d, policy=%s, hash=%s",
            safe_name,
            file_type,
            len(file_bytes),
            policy,
            content_hash[:12],
        )

        # Duplicate detection (FR-15)
        hash_matches = self.registry.find_indexed_by_hash(content_hash)
        same_name_docs = self.registry.find_by_filename(safe_name)

        upload_status: Literal["indexed", "skipped", "replaced", "versioned", "failed"] = "indexed"
        duplicate_detected = False
        version = 1
        replaced_notes = ""

        if hash_matches:
            duplicate_detected = True
            existing = hash_matches[0]
            if policy == "skip":
                msg = (
                    f"Duplicate detected by content hash (matches '{existing.filename}', "
                    f"id={existing.document_id}). Policy 'skip' applied: kept existing "
                    f"{existing.chunk_count} chunks without re-indexing."
                )
                logger.info("Duplicate skipped for '%s': existing_id=%s", safe_name, existing.document_id)
                return UploadResponse(
                    document_id=existing.document_id,
                    filename=existing.filename,
                    file_type=existing.file_type,
                    status="skipped",
                    duplicate_detected=True,
                    duplicate_policy=policy,
                    message=msg,
                    chunk_count=existing.chunk_count,
                    version=existing.version,
                )
            if policy == "replace":
                total_deleted_vecs = 0
                for prev in hash_matches:
                    d_vecs, _ = self._delete_record_and_assets(prev)
                    total_deleted_vecs += d_vecs
                upload_status = "replaced"
                replaced_notes = (
                    f"Duplicate detected by content hash. Policy 'replace' applied: removed "
                    f"{len(hash_matches)} prior record(s) and {total_deleted_vecs} vector(s) before re-indexing."
                )
                logger.info("Duplicate replace executed for '%s': removed_vectors=%d", safe_name, total_deleted_vecs)
            elif policy == "version":
                max_ver = self.registry.get_max_version_for_filename(safe_name)
                version = max(max_ver + 1, existing.version + 1)
                upload_status = "versioned"
                replaced_notes = (
                    f"Duplicate content hash detected (matches '{existing.filename}' v{existing.version}). "
                    f"Policy 'version' applied: indexed as version v{version}."
                )
        elif same_name_docs:
            indexed_same_name = [d for d in same_name_docs if d.ingestion_state == "indexed"]
            if policy == "replace" and indexed_same_name:
                duplicate_detected = True
                total_deleted_vecs = 0
                for prev in indexed_same_name:
                    d_vecs, _ = self._delete_record_and_assets(prev)
                    total_deleted_vecs += d_vecs
                upload_status = "replaced"
                replaced_notes = (
                    f"Existing document named '{safe_name}' replaced (content changed). "
                    f"Removed {total_deleted_vecs} previous vector(s)."
                )
            elif indexed_same_name:
                max_ver = self.registry.get_max_version_for_filename(safe_name)
                version = max_ver + 1
                upload_status = "versioned"
                replaced_notes = (
                    f"Updated file with existing filename '{safe_name}' indexed as version v{version}."
                )

        document_id = str(uuid.uuid4())
        stored_path = self.settings.upload_dir / f"{document_id}_{safe_name}"
        stored_path.write_bytes(file_bytes)
        upload_time = self._utc_now_iso()

        record = DocumentRecord(
            document_id=document_id,
            filename=safe_name,
            file_type=file_type,
            content_hash=content_hash,
            file_size_bytes=len(file_bytes),
            upload_time=upload_time,
            ingestion_state="processing",
            chunk_count=0,
            version=version,
            stored_path=str(stored_path),
        )
        self.registry.upsert_document(record)

        # Stage 1: Format extraction
        try:
            extraction = self._route_extractor(stored_path, file_type=file_type, filename=safe_name)
        except Exception as exc:
            err_msg = f"Extraction failed for '{safe_name}': {exc}"
            logger.error(err_msg)
            record.ingestion_state = "failed"
            record.error_details = err_msg
            self.registry.upsert_document(record)
            return UploadResponse(
                document_id=document_id,
                filename=safe_name,
                file_type=file_type,
                status="failed",
                duplicate_detected=duplicate_detected,
                duplicate_policy=policy,
                message=err_msg,
                chunk_count=0,
                version=version,
                error_details=err_msg,
            )

        if not extraction.segments:
            warn_msg = "; ".join(extraction.warnings) if extraction.warnings else "No extractable content found."
            err_msg = f"No indexable content extracted from '{safe_name}': {warn_msg}"
            logger.warning(err_msg)
            record.ingestion_state = "failed"
            record.error_details = err_msg
            record.extraction_summary = extraction.summary
            self.registry.upsert_document(record)
            return UploadResponse(
                document_id=document_id,
                filename=safe_name,
                file_type=file_type,
                status="failed",
                duplicate_detected=duplicate_detected,
                duplicate_policy=policy,
                message=err_msg,
                chunk_count=0,
                version=version,
                error_details=err_msg,
            )

        # Stage 2: Chunking
        effective_chunk_size = chunk_size or self.settings.chunk_size
        effective_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
        chunks = chunk_segments(
            extraction.segments,
            document_id=document_id,
            source_filename=safe_name,
            file_type=file_type,
            content_hash=content_hash,
            ingested_at=upload_time,
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_overlap,
        )

        # Stage 3 & 4: Embedding + ChromaDB indexing
        try:
            embeddings = self.embedding_provider.embed_texts([c.text for c in chunks])
            self.vector_store.add_chunks(chunks, embeddings)
        except Exception as exc:
            # Rollback any partial vectors on failure
            self.vector_store.delete_by_document_id(document_id)
            err_msg = f"Embedding/indexing failed for '{safe_name}': {exc}"
            logger.error(err_msg)
            record.ingestion_state = "failed"
            record.error_details = err_msg
            record.extraction_summary = extraction.summary
            self.registry.upsert_document(record)
            return UploadResponse(
                document_id=document_id,
                filename=safe_name,
                file_type=file_type,
                status="failed",
                duplicate_detected=duplicate_detected,
                duplicate_policy=policy,
                message=err_msg,
                chunk_count=0,
                version=version,
                error_details=err_msg,
            )

        record.ingestion_state = "indexed"
        record.chunk_count = len(chunks)
        record.extraction_summary = {
            **extraction.summary,
            "warnings": extraction.warnings,
            "chunk_count": len(chunks),
        }
        self.registry.upsert_document(record)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        logger.info(
            "Ingestion completed: document_id=%s, filename='%s', status=%s, chunks=%d, latency_ms=%.1f",
            document_id,
            safe_name,
            upload_status,
            len(chunks),
            elapsed_ms,
        )

        base_msg = f"Successfully indexed '{safe_name}' into {len(chunks)} chunk(s)."
        full_msg = f"{replaced_notes} {base_msg}".strip() if replaced_notes else base_msg
        return UploadResponse(
            document_id=document_id,
            filename=safe_name,
            file_type=file_type,
            status=upload_status,
            duplicate_detected=duplicate_detected,
            duplicate_policy=policy,
            message=full_msg,
            chunk_count=len(chunks),
            version=version,
        )

    def delete_document(self, document_id: str) -> DeleteResponse:
        doc = self.registry.get_document(document_id)
        if not doc:
            raise DocumentNotFoundError(document_id)

        deleted_vectors, deleted_file = self._delete_record_and_assets(doc)
        logger.info(
            "Document deleted: document_id=%s, filename='%s', deleted_vectors=%d, deleted_file=%s",
            document_id,
            doc.filename,
            deleted_vectors,
            deleted_file,
        )
        return DeleteResponse(
            document_id=document_id,
            filename=doc.filename,
            deleted_vectors=deleted_vectors,
            deleted_file=deleted_file,
            message=(
                f"Removed '{doc.filename}' (id={document_id}): deleted {deleted_vectors} vector(s) "
                f"and {'deleted stored file' if deleted_file else 'no stored file found'}."
            ),
        )
