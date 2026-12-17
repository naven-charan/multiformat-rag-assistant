"""Plain text (.txt) extractor with encoding fallback and section/pipe-table parsing."""

from __future__ import annotations

import logging
from pathlib import Path

from app.models.schemas import ExtractionResult
from app.services.text_utils import decode_text_bytes, extract_sections_and_pipe_tables

logger = logging.getLogger(__name__)


def extract_text(file_path: Path, *, source_filename: str) -> ExtractionResult:
    """Extract sections and inline pipe tables from a plain text file."""
    raw_bytes = file_path.read_bytes()
    if not raw_bytes.strip():
        raise ValueError(f"Text file '{source_filename}' is empty.")

    text, encoding_used = decode_text_bytes(raw_bytes)
    segments, _ = extract_sections_and_pipe_tables(
        text,
        source_filename=source_filename,
        extraction_method="text_reader",
    )

    logger.info(
        "Text extraction finished for '%s': encoding=%s, segments=%d",
        source_filename,
        encoding_used,
        len(segments),
    )
    return ExtractionResult(
        segments=segments,
        summary={
            "encoding": encoding_used,
            "character_count": len(text),
            "segment_count": len(segments),
        },
    )
