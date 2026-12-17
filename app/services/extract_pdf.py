"""PDF extractor handling selectable text, native tables, and scanned-page OCR fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pdfplumber
from PIL import Image

from app.models.schemas import ExtractedSegment, ExtractionResult
from app.services.extract_image import ocr_pil_image
from app.services.text_utils import (
    clean_cell,
    detect_heading,
    extract_sections_and_pipe_tables,
    format_table_row_chunk,
)

logger = logging.getLogger(__name__)


def _infer_table_caption(
    plumber_page: pdfplumber.page.Page,
    table_bbox: tuple[float, float, float, float],
    fallback_name: str,
    current_section: str | None,
) -> tuple[str, str | None]:
    """Find a caption/heading right above a table and any short note right below it."""
    words = plumber_page.extract_words(keep_blank_chars=False) or []
    x0, top, x1, bottom = table_bbox

    lines_above: dict[int, list[dict[str, Any]]] = {}
    lines_below: dict[int, list[dict[str, Any]]] = {}

    for word in words:
        w_top = float(word.get("top", 0.0))
        w_bottom = float(word.get("bottom", 0.0))
        bucket = round(w_top / 4.0)
        if top - 45.0 <= w_bottom <= top + 2.0:
            lines_above.setdefault(bucket, []).append(word)
        elif bottom - 2.0 <= w_top <= bottom + 30.0:
            lines_below.setdefault(bucket, []).append(word)

    caption = None
    for bucket in sorted(lines_above.keys(), reverse=True):
        line_text = " ".join(w["text"] for w in sorted(lines_above[bucket], key=lambda item: item["x0"])).strip()
        if not line_text:
            continue
        if "table" in line_text.lower() or detect_heading(line_text):
            caption = line_text
            break
        if len(line_text) <= 80:
            caption = line_text
            break

    notes = None
    for bucket in sorted(lines_below.keys()):
        line_text = " ".join(w["text"] for w in sorted(lines_below[bucket], key=lambda item: item["x0"])).strip()
        if line_text and line_text.lower().startswith(("note", "unit", "footnote", "*")):
            notes = line_text
            break

    table_name = caption or fallback_name
    return table_name, notes


def _extract_non_table_text(
    plumber_page: pdfplumber.page.Page,
    table_bboxes: list[tuple[float, float, float, float]],
) -> str:
    """Extract text on a page outside detected table bounding boxes."""
    if not table_bboxes:
        return (plumber_page.extract_text() or "").strip()

    def _outside_tables(obj: dict[str, Any]) -> bool:
        if "x0" not in obj or "top" not in obj:
            return True
        cx = (float(obj["x0"]) + float(obj.get("x1", obj["x0"]))) / 2.0
        cy = (float(obj["top"]) + float(obj.get("bottom", obj["top"]))) / 2.0
        for bx0, btop, bx1, bbottom in table_bboxes:
            if (bx0 - 2.0) <= cx <= (bx1 + 2.0) and (btop - 2.0) <= cy <= (bbottom + 2.0):
                return False
        return True

    filtered = plumber_page.filter(_outside_tables)
    return (filtered.extract_text() or "").strip()


def extract_pdf(
    file_path: Path,
    *,
    source_filename: str,
    min_text_chars: int = 30,
    ocr_preprocess: bool = True,
    tesseract_cmd: str = "",
) -> ExtractionResult:
    """Extract page text, native tables, and scanned-page OCR fallback from a PDF."""
    segments: list[ExtractedSegment] = []
    warnings: list[str] = []
    text_pages = 0
    ocr_pages = 0
    table_count = 0
    current_section: str | None = None

    try:
        fitz_doc = fitz.open(str(file_path))
        plumber_doc = pdfplumber.open(str(file_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to open PDF '{source_filename}': {exc}") from exc

    try:
        total_pages = len(fitz_doc)
        for idx in range(total_pages):
            page_num = idx + 1
            fitz_page = fitz_doc[idx]
            plumber_page = plumber_doc.pages[idx]
            selectable_text = (fitz_page.get_text("text") or "").strip()

            # Low/no-text page -> OCR fallback
            if len(selectable_text) < min_text_chars:
                ocr_pages += 1
                try:
                    pix = fitz_page.get_pixmap(dpi=300)
                    mode = "RGBA" if pix.alpha else "RGB"
                    pil_img = Image.frombytes(mode, [pix.width, pix.height], pix.samples).convert("RGB")
                    ocr_seg = ocr_pil_image(
                        pil_img,
                        source_filename=source_filename,
                        page_number=page_num,
                        preprocess=ocr_preprocess,
                        tesseract_cmd=tesseract_cmd,
                    )
                    if ocr_seg:
                        ocr_seg.extraction_method = "ocr_fallback"
                        ocr_seg.section = current_section
                        segments.append(ocr_seg)
                    elif selectable_text:
                        parsed, current_section = extract_sections_and_pipe_tables(
                            selectable_text,
                            source_filename=source_filename,
                            extraction_method="pymupdf_text",
                            page_number=page_num,
                            initial_section=current_section,
                        )
                        segments.extend(parsed)
                    else:
                        warnings.append(f"PDF page {page_num} had no selectable text and OCR found no text.")
                except Exception as exc:
                    if selectable_text:
                        warnings.append(f"PDF page {page_num} OCR fallback failed ({exc}); kept sparse selectable text.")
                        parsed, current_section = extract_sections_and_pipe_tables(
                            selectable_text,
                            source_filename=source_filename,
                            extraction_method="pymupdf_text",
                            page_number=page_num,
                            initial_section=current_section,
                        )
                        segments.extend(parsed)
                    else:
                        raise RuntimeError(
                            f"PDF page {page_num} appears scanned (no selectable text) and OCR fallback failed: {exc}"
                        ) from exc
                continue

            # Selectable-text page: extract native tables first, then outside-table prose
            text_pages += 1
            detected_tables = plumber_page.find_tables() or []
            table_bboxes: list[tuple[float, float, float, float]] = []

            for tbl in detected_tables:
                raw_rows = tbl.extract() or []
                cleaned_rows = [
                    [clean_cell(c) for c in row]
                    for row in raw_rows
                    if row and any(clean_cell(c) for c in row)
                ]
                if len(cleaned_rows) < 2:
                    continue

                table_bboxes.append(tuple(float(v) for v in tbl.bbox))
                table_count += 1
                headers = cleaned_rows[0]
                table_name, notes = _infer_table_caption(
                    plumber_page,
                    tuple(float(v) for v in tbl.bbox),
                    fallback_name=f"Table {table_count}",
                    current_section=current_section,
                )
                table_section = table_name if table_name != f"Table {table_count}" else None
                for row_idx, row_vals in enumerate(cleaned_rows[1:], start=1):
                    chunk_text = format_table_row_chunk(
                        source_filename=source_filename,
                        columns=headers,
                        row_values=row_vals,
                        row_number=row_idx,
                        table_name=table_name,
                        page_number=page_num,
                        section=table_section,
                        notes=notes,
                    )
                    segments.append(
                        ExtractedSegment(
                            text=chunk_text,
                            content_type="table_row",
                            extraction_method="pdfplumber_table",
                            page_number=page_num,
                            section=table_section,
                            table_name=table_name,
                            row_number=row_idx,
                        )
                    )

            non_table_text = _extract_non_table_text(plumber_page, table_bboxes)
            if non_table_text:
                parsed, current_section = extract_sections_and_pipe_tables(
                    non_table_text,
                    source_filename=source_filename,
                    extraction_method="pdfplumber_text",
                    page_number=page_num,
                    initial_section=current_section,
                )
                segments.extend(parsed)
    finally:
        fitz_doc.close()
        plumber_doc.close()

    logger.info(
        "PDF extraction finished for '%s': pages=%d, text_pages=%d, ocr_pages=%d, tables=%d, segments=%d",
        source_filename,
        total_pages,
        text_pages,
        ocr_pages,
        table_count,
        len(segments),
    )
    return ExtractionResult(
        segments=segments,
        summary={
            "total_pages": total_pages,
            "text_pages": text_pages,
            "ocr_pages": ocr_pages,
            "tables_extracted": table_count,
            "segment_count": len(segments),
        },
        warnings=warnings,
    )
