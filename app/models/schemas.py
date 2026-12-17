"""Request, response, and internal pipeline schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ExtractedSegment(BaseModel):
    """Normalized segment emitted by format-specific extractors."""

    text: str
    content_type: Literal["text", "table_row", "csv_row", "ocr_text"]
    extraction_method: str
    page_number: int | None = None
    section: str | None = None
    table_name: str | None = None
    row_number: int | None = None
    ocr_status: str | None = None
    ocr_confidence: float | None = None
    extra_metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    """Output of extracting a single uploaded file."""

    segments: list[ExtractedSegment] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ChunkRecord(BaseModel):
    """Chunk ready for embedding and ChromaDB indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]


class DocumentRecord(BaseModel):
    """Persisted inventory metadata for an uploaded document."""

    document_id: str
    filename: str
    file_type: str
    content_hash: str
    file_size_bytes: int
    upload_time: str
    ingestion_state: Literal["processing", "indexed", "failed"]
    chunk_count: int = 0
    version: int = 1
    stored_path: str
    error_details: str | None = None
    extraction_summary: dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(BaseModel):
    """Response model for GET /documents."""

    documents: list[DocumentRecord]
    total_documents: int
    total_chunks: int


class UploadResponse(BaseModel):
    """Response model for POST /documents."""

    document_id: str
    filename: str
    file_type: str
    status: Literal["indexed", "skipped", "replaced", "versioned", "failed"]
    duplicate_detected: bool = False
    duplicate_policy: str
    message: str
    chunk_count: int = 0
    version: int = 1
    error_details: str | None = None


class DeleteResponse(BaseModel):
    """Response model for DELETE /documents/{id}."""

    document_id: str
    filename: str
    deleted_vectors: int
    deleted_file: bool
    message: str


class ChatFilters(BaseModel):
    """Optional metadata filters for retrieval."""

    file_type: str | None = None
    source_filename: str | None = None
    document_id: str | None = None
    content_type: str | None = None


class ChatMessage(BaseModel):
    """Single message in optional conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=30)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    filters: ChatFilters | None = None
    history: list[ChatMessage] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Question cannot be empty or whitespace only.")
        return stripped


class SourceCitation(BaseModel):
    """Retrieved evidence snippet and citation metadata."""

    citation_label: str
    document_id: str
    source_filename: str
    file_type: str
    similarity: float
    snippet: str
    page_number: int | None = None
    section: str | None = None
    table_name: str | None = None
    row_number: int | None = None
    extraction_method: str | None = None


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    retrieved_count: int = 0
    insufficient_evidence: bool = False
    latency_ms: float = 0.0
    model: str = ""


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: Literal["ok", "degraded"]
    app_name: str
    vector_store_status: str
    collection_name: str
    total_documents: int
    total_vectors: int
    llm_provider: str
    llm_model: str
    embedding_model: str
