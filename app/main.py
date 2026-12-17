"""FastAPI entrypoint exposing document management, RAG chat, and health endpoints."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, configure_logging, get_settings
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentListResponse,
    DocumentRecord,
    HealthResponse,
    UploadResponse,
)
from app.services.embeddings import EmbeddingProvider, create_embedding_provider
from app.services.ingestion import DocumentNotFoundError, IngestionError, IngestionService
from app.services.rag_chat import LLMServiceError, RagChatService
from app.services.vector_store import ChromaVectorStore, DocumentRegistry

logger = logging.getLogger(__name__)


class AppContainer:
    """Holds singleton service instances for the running FastAPI app."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.registry = DocumentRegistry(settings.registry_db_path)
        self.vector_store = ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            collection_name=settings.chroma_collection_name,
        )
        self.embedding_provider: EmbeddingProvider = create_embedding_provider(settings)
        self.ingestion_service = IngestionService(
            settings=settings,
            registry=self.registry,
            vector_store=self.vector_store,
            embedding_provider=self.embedding_provider,
        )
        self.chat_service = RagChatService(
            settings=settings,
            registry=self.registry,
            vector_store=self.vector_store,
            embedding_provider=self.embedding_provider,
        )


def create_app(custom_settings: Settings | None = None, container: AppContainer | None = None) -> FastAPI:
    """Application factory supporting custom test settings and dependency injection."""
    settings = custom_settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if not hasattr(fastapi_app.state, "container") or fastapi_app.state.container is None:
            fastapi_app.state.container = container or AppContainer(settings)
        logger.info(
            "Started %s (collection=%s, llm=%s/%s)",
            settings.app_name,
            settings.chroma_collection_name,
            settings.llm_provider,
            settings.llm_model,
        )
        yield
        logger.info("Shutting down %s", settings.app_name)

    application = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Multiformat Document RAG Assistant API powered by FastAPI and persistent ChromaDB.",
        lifespan=lifespan,
    )
    if container is not None:
        application.state.container = container

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_container(request: Request) -> AppContainer:
        if not hasattr(request.app.state, "container") or request.app.state.container is None:
            request.app.state.container = AppContainer(settings)
        return request.app.state.container

    @application.exception_handler(IngestionError)
    async def handle_ingestion_error(_: Request, exc: IngestionError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @application.exception_handler(LLMServiceError)
    async def handle_llm_error(_: Request, exc: LLMServiceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @application.get("/", tags=["System"])
    def root(deps: AppContainer = Depends(get_container)) -> dict[str, str]:
        return {
            "app": deps.settings.app_name,
            "docs": "/docs",
            "health": "/health",
        }

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(deps: AppContainer = Depends(get_container)) -> HealthResponse:
        vs_status, total_vectors = deps.vector_store.health_check()
        docs = deps.registry.list_documents()
        overall: Literal["ok", "degraded"] = "ok" if vs_status == "ok" else "degraded"
        return HealthResponse(
            status=overall,
            app_name=deps.settings.app_name,
            vector_store_status=vs_status,
            collection_name=deps.settings.chroma_collection_name,
            total_documents=len(docs),
            total_vectors=total_vectors,
            llm_provider=deps.settings.llm_provider,
            llm_model=deps.settings.llm_model,
            embedding_model=deps.settings.embedding_model,
        )

    @application.post("/documents", response_model=UploadResponse, tags=["Documents"])
    async def upload_document(
        file: UploadFile = File(...),
        duplicate_policy: Literal["skip", "replace", "version"] | None = Form(default=None),
        chunk_size: int | None = Form(default=None),
        chunk_overlap: int | None = Form(default=None),
        deps: AppContainer = Depends(get_container),
    ):
        file_bytes = await file.read()
        result = deps.ingestion_service.ingest_bytes(
            filename=file.filename or "upload",
            file_bytes=file_bytes,
            duplicate_policy=duplicate_policy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if result.status == "failed":
            return JSONResponse(status_code=422, content=result.model_dump())
        return result

    @application.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
    def list_documents(deps: AppContainer = Depends(get_container)) -> DocumentListResponse:
        docs = deps.registry.list_documents()
        total_chunks = sum(d.chunk_count for d in docs if d.ingestion_state == "indexed")
        return DocumentListResponse(
            documents=docs,
            total_documents=len(docs),
            total_chunks=total_chunks,
        )

    @application.get("/documents/{document_id}", response_model=DocumentRecord, tags=["Documents"])
    def get_document(
        document_id: str,
        deps: AppContainer = Depends(get_container),
    ) -> DocumentRecord:
        doc = deps.registry.get_document(document_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' was not found.")
        return doc

    @application.delete("/documents/{document_id}", response_model=DeleteResponse, tags=["Documents"])
    def delete_document(
        document_id: str,
        deps: AppContainer = Depends(get_container),
    ) -> DeleteResponse:
        try:
            return deps.ingestion_service.delete_document(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=exc.message) from exc

    @application.post("/chat", response_model=ChatResponse, tags=["Chat"])
    def chat(
        payload: ChatRequest,
        deps: AppContainer = Depends(get_container),
    ) -> ChatResponse:
        return deps.chat_service.answer_question(payload)

    return application


app = create_app()
