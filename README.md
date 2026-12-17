# Multiformat Document RAG Assistant

A web-based Retrieval-Augmented Generation (RAG) chatbot and knowledge base manager built with **FastAPI**, **Streamlit**, **ChromaDB**, **Sentence Transformers**, and **Tesseract OCR**.

It ingests **PDF** (selectable text, native tables, and scanned-page OCR fallback), **DOCX**, **TXT**, **CSV**, and **images** (`PNG`, `JPG/JPEG`, `TIFF`), preserves table and CSV row-column relationships during indexing, persists vectors and document inventory across restarts, and generates strictly grounded answers with inline source citations.

---

## Screenshots

### Chat Assistant (Grounded Answers & Source Citations)
![Chat Assistant UI showing grounded answer and expanded citation snippets](docs/screenshots/chat_assistant.png)

### Knowledge Base & Document Management
![Knowledge Base UI showing file upload, progress status, duplicate policy, and document inventory](docs/screenshots/knowledge_base.png)

### FastAPI Interactive API Docs (`/docs`)
![FastAPI Swagger UI showing document, chat, and health endpoints](docs/screenshots/api_docs.png)

---

## Project Structure

```text
rag-intern-project/
├── app/
│   ├── main.py                  # FastAPI routes (/documents, /chat, /health)
│   ├── config.py                # Pydantic settings & logging config
│   ├── models/
│   │   └── schemas.py           # Request/response & pipeline Pydantic schemas
│   └── services/
│       ├── ingestion.py         # Validation, SHA-256 hashing, duplicate policy, orchestration
│       ├── extract_pdf.py       # PyMuPDF + pdfplumber table/prose extraction + OCR fallback
│       ├── extract_docx.py      # DOCX heading/prose/native-table extraction
│       ├── extract_csv.py       # Header & delimiter/encoding-aware row extraction
│       ├── extract_text.py      # TXT extraction with pipe-table & section detection
│       ├── extract_image.py     # Tesseract OCR + Pillow/NumPy preprocessing & multi-page TIFF
│       ├── text_utils.py        # Shared decoding, heading detection, Section 5 table serializer
│       ├── chunking.py          # Context-preserving prose chunking & intact table rows
│       ├── embeddings.py        # SentenceTransformers & OpenAI-compatible embedding wrapper
│       ├── vector_store.py      # Persistent ChromaDB + SQLite document inventory registry
│       └── rag_chat.py          # Vector search, metadata filters, grounded prompt, citations
├── ui/
│   └── app.py                   # Streamlit UI (Chat Assistant separate from Knowledge Base)
├── docs/
│   └── screenshots/             # Project build UI & API screenshots
├── sample_data/
│   ├── generate_samples.py      # Script to regenerate synthetic test files
│   ├── equipment_specs.csv
│   ├── maintenance_manual.txt
│   ├── maintenance_manual.docx
│   ├── maintenance_manual.pdf
│   ├── table_test.pdf
│   ├── image_ocr_test.png
│   └── image_ocr_rotated.png
├── data/
│   ├── uploads/                 # Original uploaded files (persisted locally)
│   ├── chroma/                  # Persistent ChromaDB collection files
│   └── documents.db             # Persistent SQLite document inventory
├── tests/
│   ├── conftest.py
│   ├── test_extractors.py
│   ├── test_ingestion.py
│   ├── test_document_delete.py
│   └── test_rag_answers.py
├── .github/workflows/
│   └── ci.yml                   # GitHub Actions CI running pytest + Tesseract
├── .env.example
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### 1. System Prerequisites

- **Python 3.11+**
- **Tesseract OCR** (required for image uploads and scanned PDF fallback):
  - **macOS (Homebrew)**: `brew install tesseract`
  - **Ubuntu / Debian**: `sudo apt-get update && sudo apt-get install -y tesseract-ocr`
  - **Windows**: Install Tesseract OCR and set `TESSERACT_CMD` in `.env` if not on `PATH`.

### 2. Python Virtual Environment & Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy `.env.example` to `.env` (never commit `.env` or API keys):

```bash
cp .env.example .env
```

#### Option A: Local LLM with Ollama (Default)

```bash
ollama serve
ollama pull llama3.2
```

In `.env`:
```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2
LLM_BASE_URL=http://localhost:11434
```

#### Option B: OpenAI-Compatible API

In `.env`:
```env
LLM_PROVIDER=openai_compatible
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your_api_key_here
```

---

## Running the Application

Start the **FastAPI backend** and **Streamlit frontend** in two terminals:

### Terminal 1 — FastAPI Backend
```bash
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API docs are available at `http://localhost:8000/docs`.

### Terminal 2 — Streamlit UI
```bash
source .venv/bin/activate
streamlit run ui/app.py
```
Open `http://localhost:8501` in your browser.

---

## API Endpoints

| Method & Route | Purpose | Behavior |
|---|---|---|
| `POST /documents` | Upload & ingest file | Validates size/extension, applies duplicate policy (`skip`, `replace`, `version`), extracts, chunks, embeds, and indexes in ChromaDB |
| `GET /documents` | List documents | Returns persisted inventory (filename, type, upload time, state, chunk count, errors) |
| `GET /documents/{id}` | Document details | Returns full metadata and extraction summary |
| `DELETE /documents/{id}` | Remove document | Deletes ChromaDB vectors, uploaded file on disk, and inventory row |
| `POST /chat` | Ask a question | Embeds query, searches ChromaDB with `top_k`, `similarity_threshold`, and optional `filters`, and generates a grounded answer with citations |
| `GET /health` | Health check | Reports API, ChromaDB vector store, document count, and active models |

---

## Key Design Decisions

- **Table & CSV Structure Preservation**: Rather than indexing isolated table cells, every PDF/DOCX table row, inline pipe table row, and CSV row is serialized with source location, table/section name, ordered column headers, and row index (e.g., `Source: table_test.pdf | Page: 2 | Table: Table 1` / `Columns: Code, Alarm, Cause, Action` / `Row 1: E104 | ...`).
- **Scanned PDF OCR Fallback**: PDF pages with fewer than `MIN_PDF_TEXT_CHARS` (default `30`) selectable characters are rendered at 300 DPI via PyMuPDF and processed with Tesseract OCR (`extraction_method="ocr_fallback"`).
- **Duplicate Handling (`DUPLICATE_POLICY`)**: SHA-256 content hashes detect identical uploads and apply `skip`, `replace`, or `version` with clear user feedback.
- **Grounded Prompting**: The system prompt instructs the LLM to answer strictly from retrieved context, cite sources inline (`[filename, page N]`, `[filename, Table N, row M]`, `[filename, CSV row R]`), explain conflicting sources, refuse unsupported claims, and treat document contents strictly as untrusted data.

---

## Running Tests & Sample Data

Regenerate synthetic test files (optional, already present in `sample_data/`):
```bash
python sample_data/generate_samples.py
```

Run the test suite:
```bash
pytest -v
```
