"""Tests for document deletion, vector cleanup, and post-delete RAG isolation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import SAMPLE_DATA_DIR


def test_delete_document_removes_vectors_file_and_inventory(api_client: TestClient) -> None:
    csv_res = api_client.post(
        "/documents",
        files={"file": ("equipment_specs.csv", (SAMPLE_DATA_DIR / "equipment_specs.csv").read_bytes())},
    )
    assert csv_res.status_code == 200
    csv_id = csv_res.json()["document_id"]

    txt_res = api_client.post(
        "/documents",
        files={"file": ("maintenance_manual.txt", (SAMPLE_DATA_DIR / "maintenance_manual.txt").read_bytes())},
    )
    assert txt_res.status_code == 200
    txt_id = txt_res.json()["document_id"]
    txt_chunks = txt_res.json()["chunk_count"]

    detail = api_client.get(f"/documents/{csv_id}").json()
    stored_path = Path(detail["stored_path"])
    assert stored_path.exists()

    health_before = api_client.get("/health").json()
    assert health_before["total_documents"] == 2
    assert health_before["total_vectors"] == 3 + txt_chunks

    # Delete CSV document
    del_res = api_client.delete(f"/documents/{csv_id}")
    assert del_res.status_code == 200
    del_body = del_res.json()
    assert del_body["deleted_vectors"] == 3
    assert del_body["deleted_file"] is True
    assert not stored_path.exists()

    # Verify inventory and Chroma vectors updated
    assert api_client.get(f"/documents/{csv_id}").status_code == 404
    inv = api_client.get("/documents").json()
    assert inv["total_documents"] == 1
    assert inv["documents"][0]["document_id"] == txt_id

    health_after = api_client.get("/health").json()
    assert health_after["total_vectors"] == txt_chunks

    # Querying specifically for deleted CSV yields 0 hits
    filtered_chat = api_client.post(
        "/chat",
        json={
            "question": "What voltage does the detector use?",
            "filters": {"source_filename": "equipment_specs.csv"},
        },
    )
    assert filtered_chat.status_code == 200
    assert filtered_chat.json()["insufficient_evidence"] is True
    assert filtered_chat.json()["citations"] == []

    # Acceptance test 8: remaining indexed manual still supports 24 V independently
    unfiltered_chat = api_client.post(
        "/chat",
        json={"question": "What voltage does the detector use?"},
    )
    assert unfiltered_chat.status_code == 200
    body = unfiltered_chat.json()
    assert "24 V" in body["answer"]
    assert all(c["source_filename"] != "equipment_specs.csv" for c in body["citations"])

    # Removing remaining manual causes voltage question to fail gracefully
    assert api_client.delete(f"/documents/{txt_id}").status_code == 200
    empty_chat = api_client.post("/chat", json={"question": "What voltage does the detector use?"})
    assert empty_chat.status_code == 200
    assert empty_chat.json()["insufficient_evidence"] is True


def test_delete_missing_document_returns_404(api_client: TestClient) -> None:
    res = api_client.delete("/documents/non-existent-id")
    assert res.status_code == 404
