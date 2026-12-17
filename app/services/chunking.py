"""Context-aware text and table chunking utilities."""

from __future__ import annotations

import re

from app.models.schemas import ChunkRecord, ExtractedSegment

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _build_context_prefix(
    source_filename: str,
    segment: ExtractedSegment,
) -> str:
    """Build a concise provenance header for prose and OCR chunks."""
    parts = [f"Source: {source_filename}"]
    if segment.page_number is not None:
        parts.append(f"Page: {segment.page_number}")
    if segment.section:
        parts.append(f"Section: {segment.section}")
    if segment.table_name and segment.content_type not in ("table_row", "csv_row"):
        parts.append(f"Table: {segment.table_name}")
    return "[" + " | ".join(parts) + "]\n"


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph by sentences and then words without breaking words."""
    if len(piece) <= max_chars:
        return [piece]

    sentences = _SENTENCE_SPLIT_RE.split(piece)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                parts.append(current)
                current = ""
            words = sentence.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip()
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        parts.append(word_buf)
                    word_buf = word[:max_chars] if len(word) > max_chars else word
            if word_buf:
                parts.append(word_buf)
        else:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    parts.append(current)
                current = sentence
    if current:
        parts.append(current)
    return parts


def _overlap_tail(text: str, overlap: int) -> str:
    """Extract up to `overlap` trailing characters on a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    slice_start = len(text) - overlap
    tail = text[slice_start:]
    space_idx = tail.find(" ")
    if space_idx != -1 and space_idx < len(tail) - 1:
        return tail[space_idx + 1 :].strip()
    return tail.strip()


def split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split prose text into overlapping chunks along paragraph, line, and sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    effective_overlap = min(chunk_overlap, max(0, chunk_size // 2))
    raw_units: list[str] = []
    for para in cleaned.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            raw_units.append(para)
        else:
            for line in para.split("\n"):
                line = line.strip()
                if line:
                    raw_units.extend(_split_long_piece(line, chunk_size))

    chunks: list[str] = []
    buffer = ""
    for unit in raw_units:
        candidate = f"{buffer}\n{unit}".strip() if buffer else unit
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
                overlap_text = _overlap_tail(buffer, effective_overlap)
                if overlap_text and len(overlap_text) + len(unit) + 1 <= chunk_size:
                    buffer = f"{overlap_text}\n{unit}".strip()
                else:
                    buffer = unit
            else:
                chunks.append(unit)
                buffer = ""

    if buffer:
        chunks.append(buffer)
    return chunks


def _build_metadata(
    *,
    document_id: str,
    source_filename: str,
    file_type: str,
    content_hash: str,
    ingested_at: str,
    chunk_index: int,
    segment: ExtractedSegment,
) -> dict[str, str | int | float | bool]:
    """Create ChromaDB-safe metadata (no None values)."""
    meta: dict[str, str | int | float | bool] = {
        "document_id": document_id,
        "source_filename": source_filename,
        "file_type": file_type,
        "content_hash": content_hash,
        "ingested_at": ingested_at,
        "chunk_index": chunk_index,
        "content_type": segment.content_type,
        "extraction_method": segment.extraction_method,
    }
    if segment.page_number is not None:
        meta["page_number"] = int(segment.page_number)
    if segment.section:
        meta["section"] = str(segment.section)[:200]
    if segment.table_name:
        meta["table_name"] = str(segment.table_name)[:200]
    if segment.row_number is not None:
        meta["row_number"] = int(segment.row_number)
    if segment.ocr_status:
        meta["ocr_status"] = str(segment.ocr_status)
    if segment.ocr_confidence is not None:
        meta["ocr_confidence"] = float(segment.ocr_confidence)
    return meta


def chunk_segments(
    segments: list[ExtractedSegment],
    *,
    document_id: str,
    source_filename: str,
    file_type: str,
    content_hash: str,
    ingested_at: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[ChunkRecord]:
    """Convert extracted segments into contextualized chunks without splitting table rows."""
    records: list[ChunkRecord] = []
    chunk_idx = 0

    for segment in segments:
        raw_text = segment.text.strip()
        if not raw_text:
            continue

        # Preserve complete table/CSV rows intact wherever practical (FR-06 & Section 5)
        if segment.content_type in ("table_row", "csv_row"):
            max_row_chars = max(chunk_size * 3, 2500)
            pieces = (
                [raw_text]
                if len(raw_text) <= max_row_chars
                else split_text_with_overlap(raw_text, max_row_chars, 0)
            )
            for piece in pieces:
                records.append(
                    ChunkRecord(
                        chunk_id=f"{document_id}::chunk_{chunk_idx}",
                        text=piece,
                        metadata=_build_metadata(
                            document_id=document_id,
                            source_filename=source_filename,
                            file_type=file_type,
                            content_hash=content_hash,
                            ingested_at=ingested_at,
                            chunk_index=chunk_idx,
                            segment=segment,
                        ),
                    )
                )
                chunk_idx += 1
            continue

        prefix = _build_context_prefix(source_filename, segment)
        body_budget = max(120, chunk_size - len(prefix))
        body_chunks = split_text_with_overlap(raw_text, body_budget, chunk_overlap)
        for piece in body_chunks:
            chunk_text = piece if piece.startswith("[Source:") else f"{prefix}{piece}"
            records.append(
                ChunkRecord(
                    chunk_id=f"{document_id}::chunk_{chunk_idx}",
                    text=chunk_text,
                    metadata=_build_metadata(
                        document_id=document_id,
                        source_filename=source_filename,
                        file_type=file_type,
                        content_hash=content_hash,
                        ingested_at=ingested_at,
                        chunk_index=chunk_idx,
                        segment=segment,
                    ),
                )
            )
            chunk_idx += 1

    return records
