"""Shared text decoding, heading detection, and table serialization utilities."""

from __future__ import annotations

import re
from typing import Sequence

from app.models.schemas import ExtractedSegment

_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+\S.{1,90}$")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+\S.{1,90}$")


def decode_text_bytes(raw_bytes: bytes) -> tuple[str, str]:
    """Decode raw bytes trying UTF-8 (with BOM) first, then common Windows/Latin fallbacks."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace"), "utf-8-replace"


def clean_cell(value: object) -> str:
    """Normalize cell text by collapsing internal whitespace/newlines."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", text)


def detect_heading(line: str) -> str | None:
    """Return normalized heading text if line looks like a document/section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100 or "|" in stripped:
        return None
    if _MARKDOWN_HEADING_RE.match(stripped):
        return stripped.lstrip("#").strip()
    if _NUMBERED_HEADING_RE.match(stripped) and not stripped.endswith("."):
        return stripped
    # Short title-like uppercase banner (e.g. "NORTHSTAR IMAGING — DEMO EQUIPMENT MANUAL")
    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) >= 6 and stripped == stripped.upper() and len(stripped.split()) <= 10:
        return stripped
    return None


def format_table_row_chunk(
    *,
    source_filename: str,
    columns: Sequence[str],
    row_values: Sequence[str],
    row_number: int,
    table_name: str | None = None,
    page_number: int | None = None,
    section: str | None = None,
    notes: str | None = None,
    is_csv: bool = False,
) -> str:
    """Serialize a table/CSV row preserving headers, source location, and row context."""
    cleaned_cols = [clean_cell(c) or f"col_{idx + 1}" for idx, c in enumerate(columns)]
    cleaned_vals = [clean_cell(v) for v in row_values]

    # Align lengths gracefully if row has fewer or more cells than header
    if len(cleaned_vals) < len(cleaned_cols):
        cleaned_vals.extend([""] * (len(cleaned_cols) - len(cleaned_vals)))

    header_parts = [f"Source: {source_filename}"]
    if page_number is not None:
        header_parts.append(f"Page: {page_number}")
    if section:
        header_parts.append(f"Section: {section}")
    if is_csv:
        header_parts.append("Type: CSV")
        header_parts.append(f"CSV Row: {row_number}")
    elif table_name:
        header_parts.append(f"Table: {table_name}")

    if is_csv:
        paired = [
            f"{cleaned_cols[idx] if idx < len(cleaned_cols) else f'col_{idx + 1}'}={val}"
            for idx, val in enumerate(cleaned_vals)
        ]
        row_line = f"Row {row_number}: " + " | ".join(paired)
    else:
        row_line = f"Row {row_number}: " + " | ".join(cleaned_vals)

    lines = [
        " | ".join(header_parts),
        "Columns: " + ", ".join(cleaned_cols),
        row_line,
    ]
    if notes and notes.strip():
        lines.append(f"Notes: {notes.strip()}")
    return "\n".join(lines)


def extract_sections_and_pipe_tables(
    text: str,
    *,
    source_filename: str,
    extraction_method: str,
    page_number: int | None = None,
    initial_section: str | None = None,
) -> tuple[list[ExtractedSegment], str | None]:
    """Parse plain text into prose sections and pipe-delimited table-row segments.

    Returns (segments, last_active_section).
    """
    segments: list[ExtractedSegment] = []
    current_section = initial_section
    prose_buffer: list[str] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    idx = 0
    table_counter = 0

    def flush_prose() -> None:
        nonlocal prose_buffer
        combined = "\n".join(prose_buffer).strip()
        prose_buffer = []
        if combined:
            segments.append(
                ExtractedSegment(
                    text=combined,
                    content_type="text",
                    extraction_method=extraction_method,
                    page_number=page_number,
                    section=current_section,
                )
            )

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        # Check for contiguous pipe-delimited table block (>= 2 lines with '|')
        if "|" in stripped and stripped.count("|") >= 1:
            block: list[list[str]] = []
            lookahead = idx
            while lookahead < len(lines):
                cand = lines[lookahead].strip()
                if "|" in cand and not _is_separator_row(cand):
                    cells = [clean_cell(c) for c in cand.strip("|").split("|")]
                    if len(cells) >= 2:
                        block.append(cells)
                        lookahead += 1
                        continue
                elif _is_separator_row(cand) and block:
                    lookahead += 1
                    continue
                break

            if len(block) >= 2 and _looks_like_pipe_table(block):
                flush_prose()
                table_counter += 1
                headers = block[0]
                table_name = current_section or f"Table {table_counter}"
                for row_idx, row_vals in enumerate(block[1:], start=1):
                    row_text = format_table_row_chunk(
                        source_filename=source_filename,
                        columns=headers,
                        row_values=row_vals,
                        row_number=row_idx,
                        table_name=table_name,
                        page_number=page_number,
                        section=current_section,
                    )
                    segments.append(
                        ExtractedSegment(
                            text=row_text,
                            content_type="table_row",
                            extraction_method=f"{extraction_method}_pipe_table",
                            page_number=page_number,
                            section=current_section,
                            table_name=table_name,
                            row_number=row_idx,
                        )
                    )
                idx = lookahead
                continue

        heading = detect_heading(stripped)
        if heading:
            flush_prose()
            current_section = heading
            prose_buffer.append(stripped)
        elif stripped:
            prose_buffer.append(stripped)
        elif prose_buffer and prose_buffer[-1] != "":
            prose_buffer.append("")
        idx += 1

    flush_prose()
    return segments, current_section


def _is_separator_row(line: str) -> bool:
    """Detect markdown-style table divider lines like |---|---|."""
    cleaned = line.replace("|", "").replace("-", "").replace(":", "").strip()
    return bool(line.strip()) and "-" in line and cleaned == ""


def _looks_like_pipe_table(rows: list[list[str]]) -> bool:
    """Ensure a pipe-delimited block has consistent multi-column tabular structure."""
    if len(rows) < 2:
        return False
    col_counts = [len(r) for r in rows]
    first_cols = col_counts[0]
    if first_cols < 2:
        return False
    consistent = sum(1 for c in col_counts if abs(c - first_cols) <= 1)
    return consistent == len(rows)
