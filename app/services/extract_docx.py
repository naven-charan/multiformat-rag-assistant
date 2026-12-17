"""DOCX extractor preserving document order, headings, and structured tables."""

from __future__ import annotations

import logging
from pathlib import Path

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.models.schemas import ExtractedSegment, ExtractionResult
from app.services.text_utils import (
    clean_cell,
    detect_heading,
    extract_sections_and_pipe_tables,
    format_table_row_chunk,
)

logger = logging.getLogger(__name__)


def extract_docx(file_path: Path, *, source_filename: str) -> ExtractionResult:
    """Extract paragraphs, headings, and native tables from a DOCX file."""
    try:
        doc = Document(str(file_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read DOCX '{source_filename}': {exc}") from exc

    segments: list[ExtractedSegment] = []
    warnings: list[str] = []
    current_section: str | None = None
    prose_lines: list[str] = []
    table_count = 0
    paragraph_count = 0

    def flush_prose() -> None:
        nonlocal prose_lines, current_section
        combined = "\n".join(prose_lines).strip()
        prose_lines = []
        if not combined:
            return
        parsed, last_section = extract_sections_and_pipe_tables(
            combined,
            source_filename=source_filename,
            extraction_method="python_docx",
            initial_section=current_section,
        )
        segments.extend(parsed)
        if last_section:
            current_section = last_section

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                if prose_lines and prose_lines[-1] != "":
                    prose_lines.append("")
                continue
            paragraph_count += 1
            style_name = para.style.name if para.style else ""
            is_heading = style_name.lower().startswith("heading") or bool(detect_heading(text))
            if is_heading:
                flush_prose()
                current_section = text
            prose_lines.append(text)

        elif isinstance(child, CT_Tbl):
            flush_prose()
            table_count += 1
            table = Table(child, doc)
            rows_data = []
            for row in table.rows:
                # Preserve visual cell order even when cells are horizontally merged
                row_vals = [clean_cell(cell.text) for cell in row.cells]
                if any(row_vals):
                    rows_data.append(row_vals)

            if len(rows_data) < 2:
                if rows_data:
                    warnings.append(f"DOCX table {table_count} has fewer than 2 rows; indexed as text.")
                    segments.append(
                        ExtractedSegment(
                            text=" | ".join(rows_data[0]),
                            content_type="text",
                            extraction_method="docx_table_single_row",
                            section=current_section,
                        )
                    )
                continue

            headers = rows_data[0]
            table_name = current_section or f"Table {table_count}"
            for row_idx, row_vals in enumerate(rows_data[1:], start=1):
                chunk_text = format_table_row_chunk(
                    source_filename=source_filename,
                    columns=headers,
                    row_values=row_vals,
                    row_number=row_idx,
                    table_name=table_name,
                    section=current_section,
                )
                segments.append(
                    ExtractedSegment(
                        text=chunk_text,
                        content_type="table_row",
                        extraction_method="docx_table",
                        section=current_section,
                        table_name=table_name,
                        row_number=row_idx,
                    )
                )

    flush_prose()
    logger.info(
        "DOCX extraction finished for '%s': paragraphs=%d, tables=%d, segments=%d",
        source_filename,
        paragraph_count,
        table_count,
        len(segments),
    )
    return ExtractionResult(
        segments=segments,
        summary={
            "paragraphs": paragraph_count,
            "tables": table_count,
            "segment_count": len(segments),
        },
        warnings=warnings,
    )
