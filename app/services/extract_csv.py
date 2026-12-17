"""Row-aware CSV extractor supporting encoding and delimiter fallbacks."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path

from app.models.schemas import ExtractedSegment, ExtractionResult
from app.services.text_utils import clean_cell, decode_text_bytes, format_table_row_chunk

logger = logging.getLogger(__name__)


def _detect_delimiter(sample: str) -> str:
    """Detect CSV delimiter gracefully across common separators."""
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        # Simple heuristic fallback
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        candidates = [(sep, first_line.count(sep)) for sep in (",", ";", "\t", "|")]
        best_sep, best_count = max(candidates, key=lambda item: item[1])
        return best_sep if best_count > 0 else ","


def extract_csv(file_path: Path, *, source_filename: str) -> ExtractionResult:
    """Extract CSV rows while retaining header names and row context."""
    raw_bytes = file_path.read_bytes()
    if not raw_bytes.strip():
        raise ValueError(f"CSV file '{source_filename}' is empty.")

    text, encoding_used = decode_text_bytes(raw_bytes)
    sample = "\n".join(text.splitlines()[:10])
    delimiter = _detect_delimiter(sample)

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if any(clean_cell(cell) for cell in row)]
    if not rows:
        raise ValueError(f"CSV file '{source_filename}' contains no readable rows.")

    headers = [clean_cell(col) or f"column_{idx + 1}" for idx, col in enumerate(rows[0])]
    data_rows = rows[1:]
    if not data_rows:
        return ExtractionResult(
            segments=[],
            summary={
                "encoding": encoding_used,
                "delimiter": delimiter,
                "columns": headers,
                "row_count": 0,
            },
            warnings=[f"CSV '{source_filename}' contains headers only and no data rows."],
        )

    segments: list[ExtractedSegment] = []
    for row_idx, row_vals in enumerate(data_rows, start=1):
        chunk_text = format_table_row_chunk(
            source_filename=source_filename,
            columns=headers,
            row_values=row_vals,
            row_number=row_idx,
            table_name=source_filename,
            is_csv=True,
        )
        segments.append(
            ExtractedSegment(
                text=chunk_text,
                content_type="csv_row",
                extraction_method="csv_row_parser",
                table_name=source_filename,
                row_number=row_idx,
                extra_metadata={"columns": headers},
            )
        )

    logger.info(
        "CSV extraction finished for '%s': encoding=%s, delimiter=%r, rows=%d",
        source_filename,
        encoding_used,
        delimiter,
        len(segments),
    )
    return ExtractionResult(
        segments=segments,
        summary={
            "encoding": encoding_used,
            "delimiter": delimiter,
            "columns": headers,
            "row_count": len(segments),
        },
    )
