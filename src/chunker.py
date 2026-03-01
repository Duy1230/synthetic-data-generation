"""Text chunking utilities."""

from __future__ import annotations

import hashlib
from typing import Iterator

from src.config import ChunkingConfig
from src.schemas import DomainDocument, TextChunk


def _chunk_id(doc_id: str, index: int, start_char: int, end_char: int) -> str:
    payload = f"{doc_id}:{index}:{start_char}:{end_char}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{doc_id}:{index}:{digest}"


def split_text_with_overlap(
    text: str,
    max_chunk_size: int,
    overlap: int,
) -> Iterator[tuple[str, int, int]]:
    cleaned = text.strip()
    if not cleaned:
        return

    total_length = len(cleaned)
    if total_length <= max_chunk_size:
        yield cleaned, 0, total_length
        return

    start = 0
    while start < total_length:
        hard_end = min(start + max_chunk_size, total_length)
        end = hard_end

        # Prefer splitting near a whitespace boundary for readability.
        if hard_end < total_length:
            window = cleaned[start:hard_end]
            best_split = max(window.rfind("\n"), window.rfind(" "))
            if best_split > max_chunk_size // 2:
                end = start + best_split

        chunk = cleaned[start:end].strip()
        if chunk:
            yield chunk, start, end

        if end >= total_length:
            break

        next_start = max(0, end - overlap)
        if next_start <= start:
            next_start = start + 1
        start = next_start


def iter_document_chunks(
    document: DomainDocument,
    chunking_config: ChunkingConfig,
) -> Iterator[TextChunk]:
    if not chunking_config.enabled:
        chunk_text = document.text.strip()
        if chunk_text:
            yield TextChunk(
                chunk_id=_chunk_id(document.doc_id, 0, 0, len(chunk_text)),
                doc_id=document.doc_id,
                index=0,
                text=chunk_text,
                metadata=document.metadata,
                start_char=0,
                end_char=len(chunk_text),
            )
        return

    for index, (chunk_text, start_char, end_char) in enumerate(
        split_text_with_overlap(
            text=document.text,
            max_chunk_size=chunking_config.max_chunk_size,
            overlap=chunking_config.overlap,
        )
    ):
        if not chunk_text:
            continue
        yield TextChunk(
            chunk_id=_chunk_id(document.doc_id, index, start_char, end_char),
            doc_id=document.doc_id,
            index=index,
            text=chunk_text,
            metadata=document.metadata,
            start_char=start_char,
            end_char=end_char,
        )
