"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed configuration settings for API, ingestion, storage, and RAG."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Multiformat Document RAG Assistant"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    # Storage & Persistence
    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    registry_db_path: Path = PROJECT_ROOT / "data" / "documents.db"
    chroma_collection_name: str = "rag_documents"

    # Ingestion & Chunking
    max_file_size_mb: int = Field(default=50, ge=1, le=500)
    duplicate_policy: Literal["skip", "replace", "version"] = "skip"
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    min_pdf_text_chars: int = Field(default=30, ge=0)
    ocr_preprocess: bool = True
    tesseract_cmd: str = ""

    # Embeddings
    embedding_provider: Literal["sentence_transformers", "openai_compatible"] = (
        "sentence_transformers"
    )
    embedding_model: str = "all-MiniLM-L6-v2"

    # LLM
    llm_provider: Literal["ollama", "openai_compatible"] = "ollama"
    llm_model: str = "llama3.2"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=60, ge=5, le=600)

    # Retrieval defaults
    default_top_k: int = Field(default=5, ge=1, le=30)
    default_similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    def ensure_directories(self) -> None:
        """Create required persistent storage directories if missing."""
        for path in (self.data_dir, self.upload_dir, self.chroma_dir, self.registry_db_path.parent):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings and ensure directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def configure_logging(level: str = "INFO") -> None:
    """Configure structured application logging without exposing secrets."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    # Suppress noisy third-party debug logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
