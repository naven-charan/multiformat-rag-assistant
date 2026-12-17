"""Integration tests for upload validation, duplicate handling, error states, and persistence."""

from __future__ import annotations

import shutil

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import AppContainer, create_app
from tests.conftest import (
    SAMPLE_DATA_DIR,
    DeterministicHashEmbeddingProvider,
    GroundedFakeLLMProvider,
)

HAS_TESSERACT = shutil.which("tesseract") is not None


def _upload(client: TestClient, filename: str, data: bytes, policy: str = "skip"):
    return client.post(
        "/documents",
        data={"duplicate_policy": policy},
        files={"file": (filename, data)},
    )


def test_upload_validation_errors(api_client: TestClient) -> None:
    # Unsupported extension
    res = _upload(api_client, "malware.exe", b"MZ123")
    assert res.status_code == 400
    assert "Unsupported file extension" in res.json()["detail"]

    # Empty file
    res_empty = _upload(api_client, "empty.txt", b"")
    assert res_empty.status_code == 400
    assert "empty" in res_empty.json()["detail"].lower()

    # Corrupt PDF -> failed status recorded in inventory and HTTP 422
    res_bad_pdf = _upload(api_client, "corrupt.pdf", b"%PDF-1.4-not-a-valid-pdf")
    assert res_bad_pdf.status_code == 422
    body = res_bad_pdf.json()
    assert body["status"] == "failed"
    assert body["error_details"]

    inv = api_client.get("/documents").json()
    assert any(d["filename"] == "corrupt.pdf" and d["ingestion_state"] == "failed" for d in inv["documents"])


def test_duplicate_policies_skip_replace_version(api_client: TestClient) -> None:
    csv_bytes = (SAMPLE_DATA_DIR / "equipment_specs.csv").read_bytes()

    # Initial upload
    first = _upload(api_client, "equipment_specs.csv", csv_bytes, policy="skip")
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["status"] == "indexed"
    assert first_data["chunk_count"] == 3
    first_id = first_data["document_id"]

    # Duplicate upload with policy=skip
    second = _upload(api_client, "equipment_specs.csv", csv_bytes, policy="skip")
    assert second.status_code == 200
    sec_data = second.json()
    assert sec_data["status"] == "skipped"
    assert sec_data["duplicate_detected"] is True
    assert sec_data["document_id"] == first_id
    assert "skip" in sec_data["message"].lower()
    assert api_client.get("/health").json()["total_vectors"] == 3

    # Duplicate upload with policy=replace
    replaced = _upload(api_client, "equipment_specs.csv", csv_bytes, policy="replace")
    assert replaced.status_code == 200
    rep_data = replaced.json()
    assert rep_data["status"] == "replaced"
    assert rep_data["duplicate_detected"] is True
    assert rep_data["document_id"] != first_id
    assert api_client.get("/health").json()["total_vectors"] == 3
    assert api_client.get("/documents").json()["total_documents"] == 1

    # Duplicate upload with policy=version
    versioned = _upload(api_client, "equipment_specs.csv", csv_bytes, policy="version")
    assert versioned.status_code == 200
    ver_data = versioned.json()
    assert ver_data["status"] == "versioned"
    assert ver_data["version"] == 2
    assert api_client.get("/documents").json()["total_documents"] == 2
    assert api_client.get("/health").json()["total_vectors"] == 6


def test_ingest_multiple_formats_and_persistence_across_restart(isolated_settings: Settings) -> None:
    # Session 1
    c1 = AppContainer(isolated_settings)
    c1.embedding_provider = DeterministicHashEmbeddingProvider()
    c1.ingestion_service.embedding_provider = c1.embedding_provider
    c1.chat_service.embedding_provider = c1.embedding_provider
    c1.chat_service._llm_provider = GroundedFakeLLMProvider()

    app1 = create_app(custom_settings=isolated_settings, container=c1)
    with TestClient(app1) as client1:
        files_to_ingest = [
            "equipment_specs.csv",
            "maintenance_manual.txt",
            "maintenance_manual.docx",
            "table_test.pdf",
        ]
        if HAS_TESSERACT:
            files_to_ingest.append("image_ocr_test.png")

        for fname in files_to_ingest:
            res = _upload(client1, fname, (SAMPLE_DATA_DIR / fname).read_bytes())
            assert res.status_code == 200, res.text
            assert res.json()["status"] == "indexed"

        docs_before = client1.get("/documents").json()
        health_before = client1.get("/health").json()
        assert docs_before["total_documents"] == len(files_to_ingest)
        assert health_before["total_vectors"] > 0

    # Session 2: brand new AppContainer pointing to the exact same persistent directories
    c2 = AppContainer(isolated_settings)
    c2.embedding_provider = DeterministicHashEmbeddingProvider()
    c2.ingestion_service.embedding_provider = c2.embedding_provider
    c2.chat_service.embedding_provider = c2.embedding_provider
    c2.chat_service._llm_provider = GroundedFakeLLMProvider()

    app2 = create_app(custom_settings=isolated_settings, container=c2)
    with TestClient(app2) as client2:
        docs_after = client2.get("/documents").json()
        health_after = client2.get("/health").json()
        assert docs_after["total_documents"] == docs_before["total_documents"]
        assert docs_after["total_chunks"] == docs_before["total_chunks"]
        assert health_after["total_vectors"] == health_before["total_vectors"]

        chat_res = client2.post("/chat", json={"question": "What is the maximum temperature for the DTR-500 detector?"})
        assert chat_res.status_code == 200
        assert "65" in chat_res.json()["answer"]
