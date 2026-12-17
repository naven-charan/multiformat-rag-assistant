"""Streamlit UI separating Chat Assistant from Knowledge Base / Document Management."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
SUPPORTED_EXTENSIONS = ["pdf", "docx", "txt", "csv", "png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(
    page_title="Multiformat Document RAG Assistant",
    page_icon="📚",
    layout="wide",
)


def api_get(path: str, timeout: float = 15.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(f"{API_BASE_URL}{path}")
        resp.raise_for_status()
        return resp.json()


def api_upload(
    filename: str,
    file_bytes: bytes,
    duplicate_policy: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[int, dict[str, Any]]:
    data: dict[str, str] = {"duplicate_policy": duplicate_policy}
    if chunk_size is not None:
        data["chunk_size"] = str(chunk_size)
    if chunk_overlap is not None:
        data["chunk_overlap"] = str(chunk_overlap)
    files = {"file": (filename, file_bytes)}
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{API_BASE_URL}/documents", data=data, files=files)
        try:
            payload = resp.json()
        except Exception:
            payload = {"detail": resp.text}
        return resp.status_code, payload


def api_delete(document_id: str) -> dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        resp = client.delete(f"{API_BASE_URL}/documents/{document_id}")
        resp.raise_for_status()
        return resp.json()


def api_chat(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{API_BASE_URL}/chat", json=payload)
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code, body


def render_sidebar() -> str:
    st.sidebar.title("RAG Assistant")
    page = st.sidebar.radio(
        "Workspace View",
        options=["Chat Assistant", "Knowledge Base (Documents)"],
        index=0,
        help="Document management is kept separate from Q&A chat.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Backend Status")
    try:
        health = api_get("/health", timeout=5.0)
        status_icon = "🟢" if health.get("status") == "ok" else "🟡"
        st.sidebar.caption(f"{status_icon} API: {health.get('status', 'unknown').upper()}")
        st.sidebar.caption(
            f"Documents: **{health.get('total_documents', 0)}** | "
            f"Vectors: **{health.get('total_vectors', 0)}**"
        )
        st.sidebar.caption(
            f"LLM: `{health.get('llm_provider')}/{health.get('llm_model')}`"
        )
        st.sidebar.caption(f"Embeddings: `{health.get('embedding_model')}`")
    except Exception as exc:
        st.sidebar.error(f"Backend unreachable at `{API_BASE_URL}`.\n\nDetails: {exc}")

    return page


def render_documents_page() -> None:
    st.header("Knowledge Base & Document Management")
    st.caption(
        "Upload PDF, DOCX, TXT, CSV, or images (PNG, JPG/JPEG, TIFF). "
        "Inspect extraction counts, duplicate handling, or delete indexed documents."
    )

    with st.container(border=True):
        st.subheader("Upload & Ingest Documents")
        uploaded_files = st.file_uploader(
            "Select one or more files",
            type=SUPPORTED_EXTENSIONS,
            accept_multiple_files=True,
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            duplicate_policy = st.selectbox(
                "Duplicate Policy",
                options=["skip", "replace", "version"],
                index=0,
                help=(
                    "skip: keep existing unchanged file; "
                    "replace: delete old vectors and re-index; "
                    "version: index as a new version."
                ),
            )
        with col2:
            chunk_size = st.number_input("Chunk Size (chars)", min_value=150, max_value=2000, value=600, step=50)
        with col3:
            chunk_overlap = st.number_input("Chunk Overlap (chars)", min_value=0, max_value=500, value=100, step=25)

        if st.button("Upload & Index Selected Files", type="primary", disabled=not uploaded_files):
            progress_bar = st.progress(0.0, text="Starting upload...")
            total = len(uploaded_files)
            for idx, uf in enumerate(uploaded_files, start=1):
                progress_bar.progress((idx - 1) / total, text=f"Processing {uf.name} ({idx}/{total})...")
                status_code, body = api_upload(
                    filename=uf.name,
                    file_bytes=uf.getvalue(),
                    duplicate_policy=duplicate_policy,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )
                if status_code < 300:
                    doc_status = body.get("status", "indexed")
                    msg = body.get("message", "Processed.")
                    if doc_status == "skipped":
                        st.info(f"**{uf.name}** — {msg}")
                    elif doc_status in ("replaced", "versioned"):
                        st.warning(f"**{uf.name}** — {msg}")
                    else:
                        st.success(f"**{uf.name}** — {msg}")
                else:
                    err = body.get("message") or body.get("detail") or "Upload failed."
                    st.error(f"**{uf.name}** (HTTP {status_code}) — {err}")
                progress_bar.progress(idx / total, text=f"Completed {idx}/{total} file(s).")

    st.divider()
    header_col, refresh_col = st.columns([4, 1])
    with header_col:
        st.subheader("Document Inventory")
    with refresh_col:
        if st.button("Refresh Inventory", use_container_width=True):
            st.rerun()

    try:
        inventory = api_get("/documents")
    except Exception as exc:
        st.error(f"Could not load document inventory: {exc}")
        return

    docs = inventory.get("documents", [])
    st.caption(
        f"Total documents: **{inventory.get('total_documents', 0)}** | "
        f"Total indexed chunks: **{inventory.get('total_chunks', 0)}**"
    )

    if not docs:
        st.info("No documents uploaded yet. Upload files above to build your knowledge base.")
        return

    # Confirmation banner/panel before deletion (FR-09)
    pending_id = st.session_state.get("confirm_delete_id")
    pending_name = st.session_state.get("confirm_delete_name")
    pending_chunks = st.session_state.get("confirm_delete_chunks", 0)
    if pending_id:
        with st.container(border=True):
            st.warning(
                f"Confirm deletion of **{pending_name}** (`{pending_id}`)? "
                f"This will permanently remove the file and its **{pending_chunks}** vector chunk(s) from ChromaDB."
            )
            c_yes, c_no = st.columns(2)
            with c_yes:
                if st.button("Yes, Permanently Delete", type="primary", use_container_width=True):
                    try:
                        res = api_delete(pending_id)
                        st.session_state.pop("confirm_delete_id", None)
                        st.session_state.pop("confirm_delete_name", None)
                        st.session_state.pop("confirm_delete_chunks", None)
                        st.session_state["last_delete_msg"] = res.get("message", "Deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Deletion failed: {exc}")
            with c_no:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.pop("confirm_delete_id", None)
                    st.session_state.pop("confirm_delete_name", None)
                    st.session_state.pop("confirm_delete_chunks", None)
                    st.rerun()

    if st.session_state.get("last_delete_msg"):
        st.success(st.session_state.pop("last_delete_msg"))

    for doc in docs:
        doc_id = doc["document_id"]
        state = doc["ingestion_state"]
        badge = "🟢 indexed" if state == "indexed" else ("🔴 failed" if state == "failed" else "🟡 processing")

        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([3, 1.2, 1.2, 1.5, 1.5])
            with c1:
                st.markdown(f"**{doc['filename']}** (v{doc.get('version', 1)})")
                st.caption(f"ID: `{doc_id}`")
            with c2:
                st.write(f"Type: `{doc['file_type']}`")
                st.caption(f"{doc['file_size_bytes'] / 1024:.1f} KB")
            with c3:
                st.write(badge)
                st.caption(f"Chunks: **{doc['chunk_count']}**")
            with c4:
                st.caption(f"Uploaded:\n{doc['upload_time'][:19].replace('T', ' ')} UTC")
            with c5:
                if st.button("Delete", key=f"del_{doc_id}", use_container_width=True):
                    st.session_state["confirm_delete_id"] = doc_id
                    st.session_state["confirm_delete_name"] = doc["filename"]
                    st.session_state["confirm_delete_chunks"] = doc["chunk_count"]
                    st.rerun()

            if doc.get("error_details"):
                st.error(f"Error details: {doc['error_details']}")

            with st.expander("Extraction & Metadata Details"):
                st.json(
                    {
                        "document_id": doc_id,
                        "content_hash": doc["content_hash"],
                        "extraction_summary": doc.get("extraction_summary", {}),
                    }
                )


def render_chat_page() -> None:
    top_col, btn_col = st.columns([5, 1])
    with top_col:
        st.header("Grounded Document Q&A Chat")
    with btn_col:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.rerun()

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    # Load document names for optional metadata filters
    available_filenames: list[str] = []
    try:
        inv = api_get("/documents", timeout=5.0)
        available_filenames = sorted(
            {d["filename"] for d in inv.get("documents", []) if d.get("ingestion_state") == "indexed"}
        )
    except Exception:
        pass

    st.sidebar.divider()
    st.sidebar.subheader("Retrieval Settings")
    top_k = st.sidebar.slider("Top-K Chunks", min_value=1, max_value=15, value=5)
    similarity_threshold = st.sidebar.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=0.9,
        value=0.25,
        step=0.05,
    )
    file_type_filter = st.sidebar.selectbox(
        "Filter by File Type",
        options=["All", "pdf", "docx", "txt", "csv", "png", "jpg", "tiff"],
    )
    filename_filter = st.sidebar.selectbox(
        "Filter by Filename",
        options=["All", *available_filenames],
    )
    content_type_filter = st.sidebar.selectbox(
        "Filter by Content Type",
        options=["All", "text", "table_row", "csv_row", "ocr_text"],
    )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                citations = msg.get("citations") or []
                meta_line = (
                    f"Retrieved: {msg.get('retrieved_count', 0)} chunk(s) | "
                    f"Latency: {msg.get('latency_ms', 0):.0f} ms | "
                    f"Model: `{msg.get('model', '')}`"
                )
                st.caption(meta_line)
                if citations:
                    with st.expander(f"Source Citations & Evidence Snippets ({len(citations)})"):
                        for cite in citations:
                            st.markdown(
                                f"**{cite['citation_label']}** — "
                                f"similarity `{cite['similarity']:.3f}` | "
                                f"method `{cite.get('extraction_method', 'n/a')}`"
                            )
                            st.code(cite["snippet"], language=None)

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if not prompt:
        return

    st.session_state["chat_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    filters: dict[str, str] = {}
    if file_type_filter != "All":
        filters["file_type"] = file_type_filter
    if filename_filter != "All":
        filters["source_filename"] = filename_filter
    if content_type_filter != "All":
        filters["content_type"] = content_type_filter

    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["chat_messages"][:-1][-6:]
    ]
    req_payload = {
        "question": prompt,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "filters": filters or None,
        "history": history_payload,
    }

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating grounded answer..."):
            try:
                status_code, body = api_chat(req_payload)
            except Exception as exc:
                err_msg = f"Failed to reach backend API: {exc}"
                st.error(err_msg)
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": f"Error: {err_msg}", "citations": []}
                )
                return

        if status_code >= 400:
            err_msg = body.get("detail") or "An error occurred while answering your question."
            st.error(err_msg)
            st.session_state["chat_messages"].append(
                {"role": "assistant", "content": f"Error: {err_msg}", "citations": []}
            )
            return

        answer = body.get("answer", "")
        citations = body.get("citations", [])
        retrieved_count = body.get("retrieved_count", 0)
        latency_ms = body.get("latency_ms", 0.0)
        model_name = body.get("model", "")

        st.markdown(answer)
        st.caption(
            f"Retrieved: {retrieved_count} chunk(s) | Latency: {latency_ms:.0f} ms | Model: `{model_name}`"
        )
        if citations:
            with st.expander(f"Source Citations & Evidence Snippets ({len(citations)})"):
                for cite in citations:
                    st.markdown(
                        f"**{cite['citation_label']}** — "
                        f"similarity `{cite['similarity']:.3f}` | "
                        f"method `{cite.get('extraction_method', 'n/a')}`"
                    )
                    st.code(cite["snippet"], language=None)

        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "retrieved_count": retrieved_count,
                "latency_ms": latency_ms,
                "model": model_name,
            }
        )


def main() -> None:
    selected_page = render_sidebar()
    if selected_page == "Chat Assistant":
        render_chat_page()
    else:
        render_documents_page()


if __name__ == "__main__":
    main()
