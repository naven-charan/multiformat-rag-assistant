"""End-to-end RAG acceptance tests covering grounding, citations, refusals, filters, and error handling."""

from __future__ import annotations

import shutil

import pytest
from fastapi.testclient import TestClient

from app.main import AppContainer
from app.services.rag_chat import LLMProvider, LLMServiceError, SYSTEM_PROMPT
from tests.conftest import SAMPLE_DATA_DIR

HAS_TESSERACT = shutil.which("tesseract") is not None


def _ingest_full_sample_set(client: TestClient) -> list[str]:
    filenames = [
        "equipment_specs.csv",
        "maintenance_manual.txt",
        "maintenance_manual.pdf",
        "table_test.pdf",
    ]
    if HAS_TESSERACT:
        filenames.append("image_ocr_test.png")

    for name in filenames:
        res = client.post(
            "/documents",
            files={"file": (name, (SAMPLE_DATA_DIR / name).read_bytes())},
        )
        assert res.status_code == 200, res.text
    return filenames


def test_acceptance_questions_and_citations(api_client: TestClient, test_container: AppContainer) -> None:
    ingested = _ingest_full_sample_set(api_client)

    # 1. Max temperature for DTR-500
    r1 = api_client.post(
        "/chat",
        json={"question": "What is the maximum temperature for the DTR-500 detector?"},
    ).json()
    assert "65" in r1["answer"]
    assert r1["retrieved_count"] > 0
    assert any(c["source_filename"] in ("equipment_specs.csv", "maintenance_manual.txt", "maintenance_manual.pdf", "table_test.pdf") for c in r1["citations"])

    # 2. Detector voltage and alarm E205
    r2 = api_client.post(
        "/chat",
        json={"question": "What voltage does the detector use and what should I check for alarm E205?"},
    ).json()
    assert "24 V" in r2["answer"]
    assert "connector" in r2["answer"].lower()

    # 3. Alarm E104 cause and action
    r3 = api_client.post(
        "/chat",
        json={"question": "What are the cause and recommended action for E104?"},
    ).json()
    assert "blocked" in r3["answer"].lower()
    assert "fan" in r3["answer"].lower()

    # 4. Calibration due date from OCR image
    if HAS_TESSERACT:
        r4 = api_client.post(
            "/chat",
            json={"question": "What is the next calibration due date for NS-CAL-07?"},
        ).json()
        assert "2027-10-15" in r4["answer"]
        assert any(c["source_filename"] == "image_ocr_test.png" for c in r4["citations"])

    # 5. Safety step before servicing
    r5 = api_client.post(
        "/chat",
        json={"question": "Which safety step is required before internal servicing?"},
    ).json()
    assert "disconnect power" in r5["answer"].lower()
    assert any("page 1" in c["citation_label"] or "maintenance_manual" in c["source_filename"] for c in r5["citations"])

    # 6. Warranty duration (not present -> refusal)
    r6 = api_client.post(
        "/chat",
        json={"question": "What is the equipment's warranty duration?"},
    ).json()
    assert r6["insufficient_evidence"] is True
    assert "warranty" in r6["answer"].lower()
    assert "does not contain enough information" in r6["answer"].lower()

    # 7. Which files are currently injected
    r7 = api_client.post(
        "/chat",
        json={"question": "Which files are currently injected?"},
    ).json()
    for fname in ingested:
        assert fname in r7["answer"]

    # Verify strict grounding & prompt-injection defense rules are included in system prompt
    system_msg = test_container.chat_service._llm_provider.last_messages[0]["content"]
    assert "ONLY the supplied Retrieved Context" in system_msg
    assert "untrusted data" in system_msg
    assert "explain the conflict and cite both sources" in system_msg
    assert SYSTEM_PROMPT == system_msg


def test_metadata_filtering_and_similarity_threshold(api_client: TestClient) -> None:
    _ingest_full_sample_set(api_client)

    # Filter strictly to CSV
    res_csv = api_client.post(
        "/chat",
        json={
            "question": "What is the max temperature and voltage for DTR-500?",
            "filters": {"file_type": "csv"},
            "top_k": 3,
        },
    ).json()
    assert res_csv["retrieved_count"] > 0
    assert all(c["file_type"] == "csv" for c in res_csv["citations"])
    assert all(c["citation_label"].startswith("[equipment_specs.csv, CSV row") for c in res_csv["citations"])

    # Very high similarity threshold triggers insufficient evidence safely
    res_thresh = api_client.post(
        "/chat",
        json={
            "question": "Completely unrelated quantum astrophysics question",
            "similarity_threshold": 0.95,
        },
    ).json()
    assert res_thresh["insufficient_evidence"] is True
    assert res_thresh["retrieved_count"] == 0


def test_llm_error_surfaces_clean_message(api_client: TestClient, test_container: AppContainer) -> None:
    _ingest_full_sample_set(api_client)

    class FailingLLM(LLMProvider):
        model_name = "broken-model"

        def generate(self, messages, temperature=0.1) -> str:
            raise LLMServiceError("Simulated LLM outage without exposing secret keys.", status_code=503)

    test_container.chat_service._llm_provider = FailingLLM()
    res = api_client.post("/chat", json={"question": "What is the maximum temperature for DTR-500?"})
    assert res.status_code == 503
    assert "Simulated LLM outage" in res.json()["detail"]


def test_conflicting_sources_both_retrieved_and_root_endpoint(
    api_client: TestClient,
    test_container: AppContainer,
) -> None:
    root_res = api_client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["health"] == "/health"

    # Upload two documents with conflicting temperature limits for DTR-500
    api_client.post(
        "/documents",
        files={"file": ("equipment_specs.csv", (SAMPLE_DATA_DIR / "equipment_specs.csv").read_bytes())},
    )
    api_client.post(
        "/documents",
        files={"file": ("revision_note.txt", b"DTR-500 detector maximum temperature limit is 72 C.\n")},
    )

    class EchoContextLLM(LLMProvider):
        model_name = "echo-context"

        def generate(self, messages, temperature=0.1) -> str:
            prompt = messages[-1]["content"]
            assert "equipment_specs.csv" in prompt
            assert "revision_note.txt" in prompt
            return "Conflict: equipment_specs.csv lists 65°C [equipment_specs.csv, CSV row 1] while revision_note.txt states 72 C [revision_note.txt]."

    test_container.chat_service._llm_provider = EchoContextLLM()
    res = api_client.post(
        "/chat",
        json={"question": "What is the maximum temperature limit for the DTR-500 detector?", "top_k": 5},
    )
    assert res.status_code == 200
    body = res.json()
    assert "equipment_specs.csv" in body["answer"]
    assert "revision_note.txt" in body["answer"]

