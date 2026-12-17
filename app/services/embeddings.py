"""Embedding provider wrapper supporting local SentenceTransformers and OpenAI-compatible APIs."""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod

from app.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract embedding interface."""

    model_name: str

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of document texts."""

    def embed_query(self, text: str) -> list[float]:
        """Return an embedding vector for a single search query."""
        vectors = self.embed_texts([text])
        return vectors[0]


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local embedding provider backed by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading local SentenceTransformer model '%s'...", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            model = self._get_model()
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [vec.tolist() for vec in embeddings]
        except Exception as exc:
            logger.error("Embedding generation failed with model '%s': %s", self.model_name, exc)
            raise RuntimeError(f"Failed to generate embeddings with '{self.model_name}': {exc}") from exc


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Remote embedding provider compatible with OpenAI embeddings API."""

    def __init__(self, model_name: str, api_key: str, base_url: str | None = None) -> None:
        if not api_key and (not base_url or "openai.com" in base_url):
            raise ValueError("LLM_API_KEY is required when using OpenAI embeddings.")
        self.model_name = model_name
        from openai import OpenAI

        kwargs = {"api_key": api_key or "not-needed"}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = self._client.embeddings.create(model=self.model_name, input=texts)
            return [item.embedding for item in resp.data]
        except Exception as exc:
            err_name = type(exc).__name__
            logger.error("OpenAI-compatible embedding request failed (%s)", err_name)
            raise RuntimeError(f"Embedding API request failed ({err_name}).") from exc


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured embedding provider."""
    if settings.embedding_provider == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(
            model_name=settings.embedding_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url if "11434" not in settings.llm_base_url else None,
        )
    return SentenceTransformerEmbeddingProvider(model_name=settings.embedding_model)
