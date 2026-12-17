"""Unit tests for format-specific extractors, OCR fallback, and table-preserving chunking."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from app.services.chunking import chunk_segments
from app.services.extract_csv import extract_csv
from app.services.extract_docx import extract_docx
from app.services.extract_image import extract_image
from app.services.extract_pdf import extract_pdf
from app.services.extract_text import extract_text
from tests.conftest import SAMPLE_DATA_DIR

HAS_TESSERACT = shutil.which("tesseract") is not None


def test_extract_csv_preserves_headers_and_rows() -> None:
    result = extract_csv(SAMPLE_DATA_DIR / "equipment_specs.csv", source_filename="equipment_specs.csv")
    assert len(result.segments) == 3
    first = result.segments[0]
    assert first.content_type == "csv_row"
    assert first.row_number == 1
    assert "Asset=Detector" in first.text
    assert "Model=DTR-500" in first.text
    assert "Max_Temperature_C=65" in first.text
    assert "Operating_Voltage_V=24" in first.text


def test_extract_csv_handles_semicolon_and_cp1252(tmp_path: Path) -> None:
    csv_path = tmp_path / "semicolon.csv"
    csv_bytes = "Device;Limit_Temp;Notes\nSensor;65°C;Café test\n".encode("cp1252")
    csv_path.write_bytes(csv_bytes)

    result = extract_csv(csv_path, source_filename="semicolon.csv")
    assert len(result.segments) == 1
    assert result.summary["delimiter"] == ";"
    assert "Limit_Temp=65°C" in result.segments[0].text
    assert "Café test" in result.segments[0].text


def test_extract_text_parses_sections_and_pipe_tables() -> None:
    result = extract_text(SAMPLE_DATA_DIR / "maintenance_manual.txt", source_filename="maintenance_manual.txt")
    table_rows = [s for s in result.segments if s.content_type == "table_row"]
    prose = [s for s in result.segments if s.content_type == "text"]

    assert len(table_rows) == 3
    assert any("E104" in s.text and "Columns: Code, Alarm, Likely cause, Recommended action" in s.text for s in table_rows)
    assert any("Disconnect power before servicing internal components" in s.text for s in prose)


def test_extract_docx_preserves_sections_and_tables() -> None:
    result = extract_docx(SAMPLE_DATA_DIR / "maintenance_manual.docx", source_filename="maintenance_manual.docx")
    table_rows = [s for s in result.segments if s.content_type == "table_row"]
    prose = [s for s in result.segments if s.content_type == "text"]

    assert len(table_rows) == 3
    assert table_rows[0].row_number == 1
    assert "Columns: Code, Alarm, Likely cause, Recommended action" in table_rows[0].text
    assert any("E205" in s.text and "Supply interruption or loose connector" in s.text for s in table_rows)
    assert any("DTR-500" in s.text for s in prose)


def test_extract_pdf_native_table_and_pages() -> None:
    result = extract_pdf(SAMPLE_DATA_DIR / "table_test.pdf", source_filename="table_test.pdf")
    page1_segs = [s for s in result.segments if s.page_number == 1]
    page2_tables = [s for s in result.segments if s.page_number == 2 and s.content_type == "table_row"]
    page2_prose = [s for s in result.segments if s.page_number == 2 and s.content_type == "text"]

    assert len(page1_segs) >= 1
    assert any("65 degrees Celsius" in s.text for s in page1_segs)
    assert len(page2_tables) == 3
    assert page2_tables[0].row_number == 1
    assert "Columns: Code, Alarm, Cause, Action" in page2_tables[0].text
    assert "E104" in page2_tables[0].text
    assert "Blocked inlet/fan issue" in page2_tables[0].text
    # Ensure table cells are NOT duplicated as garbled fragments on page 2
    assert page2_prose == []


@pytest.mark.skipif(not HAS_TESSERACT, reason="Tesseract OCR binary not installed")
def test_extract_image_ocr_clean_and_rotated() -> None:
    clean_res = extract_image(
        SAMPLE_DATA_DIR / "image_ocr_test.png",
        source_filename="image_ocr_test.png",
        preprocess=True,
    )
    assert len(clean_res.segments) == 1
    ocr_text = clean_res.segments[0].text
    assert "NS-CAL-07" in ocr_text
    assert "2027-10-15" in ocr_text
    assert clean_res.segments[0].ocr_status == "success"

    rot_res = extract_image(
        SAMPLE_DATA_DIR / "image_ocr_rotated.png",
        source_filename="image_ocr_rotated.png",
        preprocess=True,
    )
    assert len(rot_res.segments) == 1
    assert "NS-CAL-07" in rot_res.segments[0].text
    assert "2027-10-15" in rot_res.segments[0].text


@pytest.mark.skipif(not HAS_TESSERACT, reason="Tesseract OCR binary not installed")
def test_extract_pdf_scanned_page_ocr_fallback(tmp_path: Path) -> None:
    scanned_pdf = tmp_path / "scanned_only.pdf"
    c = canvas.Canvas(str(scanned_pdf), pagesize=letter)
    c.drawImage(ImageReader(str(SAMPLE_DATA_DIR / "image_ocr_test.png")), 50, 420, width=450, height=260)
    c.showPage()
    c.save()

    result = extract_pdf(scanned_pdf, source_filename="scanned_only.pdf", min_text_chars=30)
    assert result.summary["ocr_pages"] == 1
    assert len(result.segments) == 1
    assert result.segments[0].extraction_method == "ocr_fallback"
    assert result.segments[0].page_number == 1
    assert "NS-CAL-07" in result.segments[0].text


@pytest.mark.skipif(not HAS_TESSERACT, reason="Tesseract OCR binary not installed")
def test_extract_multipage_tiff_and_jpg(tmp_path: Path) -> None:
    # JPG test
    jpg_path = tmp_path / "label.jpg"
    with Image.open(SAMPLE_DATA_DIR / "image_ocr_test.png") as im:
        im.convert("RGB").save(jpg_path, format="JPEG")
    jpg_res = extract_image(jpg_path, source_filename="label.jpg")
    assert len(jpg_res.segments) == 1
    assert "2027-10-15" in jpg_res.segments[0].text

    # 2-page TIFF test
    tiff_path = tmp_path / "multi.tiff"
    page1 = Image.open(SAMPLE_DATA_DIR / "image_ocr_test.png").convert("RGB")
    page2 = Image.new("RGB", (700, 220), color=(255, 255, 255))
    ImageDraw.Draw(page2).text((40, 60), "CALIBRATION STATUS: VERIFIED", fill=(0, 0, 0))
    page1.save(tiff_path, format="TIFF", save_all=True, append_images=[page2])

    tiff_res = extract_image(tiff_path, source_filename="multi.tiff")
    assert tiff_res.summary["pages_processed"] == 2
    assert len(tiff_res.segments) >= 1
    assert tiff_res.segments[0].page_number == 1


def test_chunking_preserves_table_rows_and_respects_size() -> None:
    pdf_res = extract_pdf(SAMPLE_DATA_DIR / "table_test.pdf", source_filename="table_test.pdf")
    chunks = chunk_segments(
        pdf_res.segments,
        document_id="doc-1",
        source_filename="table_test.pdf",
        file_type="pdf",
        content_hash="abc123",
        ingested_at="2026-12-13T00:00:00Z",
        chunk_size=180,
        chunk_overlap=30,
    )
    table_chunks = [c for c in chunks if c.metadata["content_type"] == "table_row"]
    prose_chunks = [c for c in chunks if c.metadata["content_type"] == "text"]

    assert len(table_chunks) == 3
    assert all("Columns: Code, Alarm, Cause, Action" in c.text for c in table_chunks)
    assert len(prose_chunks) >= 2
    assert all(c.text.startswith("[Source: table_test.pdf") for c in prose_chunks)
