"""Shared pytest fixtures for isolated storage, deterministic embeddings, and mock LLM testing."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import AppContainer, create_app
from app.services.embeddings import EmbeddingProvider
from app.services.rag_chat import LLMProvider

SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class DeterministicHashEmbeddingProvider(EmbeddingProvider):
    """Fast, offline deterministic embedding provider for unit/integration tests.

    Maps character/word n-grams onto a fixed-dimension unit vector so semantically
    overlapping terms (e.g. DTR-500, E104, 24 V, NS-CAL-07, warranty) retrieve accurately
    without downloading model weights during offline CI/unit tests.
    """

    model_name = "test-hash-embeddings-v1"
    dim = 1024
    _STOP_WORDS = frozenset(
        {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
            "i", "in", "is", "it", "of", "on", "or", "should", "that", "the", "this",
            "to", "was", "what", "when", "where", "which", "with",
        }
    )

    @classmethod
    def _embed_one(cls, text: str) -> list[float]:
        vec = [0.0] * cls.dim
        tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in cls._STOP_WORDS]
        if not tokens:
            vec[0] = 1.0
            return vec
        for idx, tok in enumerate(tokens):
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:2], "little") % cls.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            weight = 2.0 if any(ch.isdigit() for ch in tok) else 1.0
            vec[bucket] += weight * sign
            # Add bigrams to improve multi-word phrase matching
            if idx + 1 < len(tokens):
                bi = f"{tok}_{tokens[idx + 1]}"
                bi_digest = hashlib.sha256(bi.encode("utf-8")).digest()
                bi_bucket = int.from_bytes(bi_digest[:2], "little") % cls.dim
                bi_sign = 1.0 if bi_digest[2] % 2 == 0 else -1.0
                vec[bi_bucket] += 0.7 * bi_sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class GroundedFakeLLMProvider(LLMProvider):
    """Deterministic grounded LLM stub that derives answers strictly from supplied context."""

    model_name = "grounded-test-llm"

    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] = []

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
        self.last_messages = messages
        user_msg = messages[-1]["content"]
        # Extract question and evidence blocks
        question = user_msg.split("USER QUESTION:\n", 1)[-1].split("\n\nProvide a concise", 1)[0].strip()
        q_lower = question.lower()
        context_section = user_msg.split("RETRIEVED CONTEXT:", 1)[-1].split("USER QUESTION:", 1)[0]
        inventory_section = user_msg.split("KNOWLEDGE BASE INVENTORY (Metadata Only):", 1)[-1].split(
            "RETRIEVED CONTEXT:", 1
        )[0]

        if "which files" in q_lower or "what files" in q_lower or "currently injected" in q_lower:
            lines = [ln.strip() for ln in inventory_section.strip().splitlines() if ln.strip().startswith("-")]
            if not lines:
                return "No files are currently indexed in the knowledge base."
            return "Currently indexed files:\n" + "\n".join(lines)

        if "warranty" in q_lower and "warranty" not in context_section.lower():
            return (
                "The knowledge base does not contain enough information — no warranty duration is present "
                "in the indexed sources. You can ask about DTR-500 specifications, alarm codes (E104/E205), "
                "or calibration due dates instead."
            )

        if "voltage" in q_lower and "24" in context_section and "e205" in q_lower:
            return (
                "The DTR-500 detector uses 24 V nominal supply, and for alarm E205 you should check the "
                "24 V supply and connector seating [equipment_specs.csv, CSV row 1] [maintenance_manual.txt]."
            )

        if "voltage" in q_lower:
            if "24" in context_section:
                return "The remaining indexed sources state the detector supply is 24 V."
            return "The knowledge base does not contain enough information about detector voltage."

        if "maximum temperature" in q_lower and "65" in context_section:
            return (
                "The maximum operating temperature for the DTR-500 detector is 65°C "
                "[equipment_specs.csv, CSV row 1]."
            )

        if "e104" in q_lower and "blocked" in context_section.lower():
            return (
                "Alarm E104 indicates detector temperature high caused by a blocked air inlet or fan failure; "
                "recommended action is to stop scanning, check the fan, and clear the air inlet "
                "[table_test.pdf, page 2, Table 1, row 1]."
            )

        if "ns-cal-07" in q_lower or "calibration due" in q_lower:
            if "2027-10-15" in context_section:
                return "The next calibration due date for NS-CAL-07 is 2027-10-15 [image_ocr_test.png]."

        if "safety" in q_lower or "internal servicing" in q_lower:
            if "disconnect power" in context_section.lower():
                return (
                    "Before internal servicing, disconnect power; only trained staff may open the equipment enclosure "
                    "[maintenance_manual.pdf, page 1]."
                )

        # Generic grounded fallback echoing first citation
        cite_match = re.search(r"--- Evidence 1 (\[[^\]]+\])", context_section)
        cite = cite_match.group(1) if cite_match else "[source]"
        return f"Based on retrieved evidence {cite}, details were found in the indexed documents."


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Create isolated temporary directories for uploads, ChromaDB, and SQLite registry."""
    data_dir = tmp_path / "data"
    settings = Settings(
        data_dir=data_dir,
        upload_dir=data_dir / "uploads",
        chroma_dir=data_dir / "chroma",
        registry_db_path=data_dir / "documents.db",
        chroma_collection_name="test_rag_collection",
        default_similarity_threshold=0.05,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def test_container(isolated_settings: Settings) -> AppContainer:
    """Create an AppContainer with offline deterministic embeddings and stub LLM."""
    container = AppContainer(isolated_settings)
    embedding_provider = DeterministicHashEmbeddingProvider()
    llm_provider = GroundedFakeLLMProvider()
    container.embedding_provider = embedding_provider
    container.ingestion_service.embedding_provider = embedding_provider
    container.chat_service.embedding_provider = embedding_provider
    container.chat_service._llm_provider = llm_provider
    return container


@pytest.fixture()
def api_client(isolated_settings: Settings, test_container: AppContainer) -> Iterable[TestClient]:
    """FastAPI TestClient backed by isolated persistent ChromaDB and SQLite."""
    app = create_app(custom_settings=isolated_settings, container=test_container)
    with TestClient(app) as client:
        yield client
