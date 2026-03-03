"""Streaming input loader for JSON/JSONL domain corpora."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

from src.config import InputConfig
from src.schemas import DomainDocument, InputFormat

LOGGER = logging.getLogger(__name__)

_AUTO_TEXT_FIELDS = (
    "text",
    "content",
    "body",
    "article",
    "document",
    "raw_text",
)


def _flatten_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        values: list[str] = []
        for item in value:
            values.extend(_flatten_text(item))
        return values
    if isinstance(value, dict):
        values = []
        for item in value.values():
            values.extend(_flatten_text(item))
        return values
    return []


def _get_nested_value(record: dict[str, Any], field_path: str) -> Any:
    current: Any = record
    for segment in field_path.split("."):
        if isinstance(current, dict):
            if segment not in current:
                return None
            current = current[segment]
            continue
        if isinstance(current, list):
            if not segment.isdigit():
                return None
            index = int(segment)
            if index < 0 or index >= len(current):
                return None
            current = current[index]
            continue
        return None
    return current


def _iter_jsonl_records(path: Path, encoding: str) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding=encoding) as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                LOGGER.warning("Skipping malformed JSONL line %s: %s", line_number, exc)
                continue
            if isinstance(payload, dict):
                yield payload
            else:
                LOGGER.warning("Skipping non-object JSONL payload at line %s", line_number)


def _iter_json_records(path: Path, encoding: str) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding=encoding) as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
        return

    if isinstance(payload, dict):
        for candidate_key in ("data", "records", "items", "documents"):
            value = payload.get(candidate_key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield item
                return
        # Treat a standalone dict as one record when no list-like child was found.
        yield payload
        return

    raise ValueError(f"Unsupported JSON root payload type: {type(payload)!r}")


def iter_source_records(input_config: InputConfig) -> Iterator[dict[str, Any]]:
    path = Path(input_config.path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if input_config.format == InputFormat.JSONL:
        yield from _iter_jsonl_records(path=path, encoding=input_config.encoding)
        return

    if input_config.format == InputFormat.JSON:
        yield from _iter_json_records(path=path, encoding=input_config.encoding)
        return

    raise ValueError(f"Unsupported input format: {input_config.format}")


def _extract_text(record: dict[str, Any], text_fields: list[str]) -> str:
    pieces: list[str] = []
    for field in text_fields:
        pieces.extend(_flatten_text(_get_nested_value(record, field)))

    if not pieces:
        for field in _AUTO_TEXT_FIELDS:
            if field in record:
                pieces.extend(_flatten_text(record[field]))

    deduped: list[str] = []
    seen: set[str] = set()
    for piece in pieces:
        if piece in seen:
            continue
        seen.add(piece)
        deduped.append(piece)
    return "\n\n".join(deduped).strip()


def _extract_metadata(record: dict[str, Any], metadata_fields: list[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for field in metadata_fields:
        value = _get_nested_value(record, field)
        if value is not None:
            metadata[field] = value
    return metadata


def iter_domain_documents(input_config: InputConfig) -> Iterator[DomainDocument]:
    for index, record in enumerate(iter_source_records(input_config), start=1):
        doc_id: str
        if input_config.id_field:
            raw_doc_id = _get_nested_value(record, input_config.id_field)
            doc_id = str(raw_doc_id) if raw_doc_id is not None else str(index)
        else:
            doc_id = str(index)

        text = _extract_text(record=record, text_fields=input_config.text_fields)
        if not text:
            LOGGER.debug("Skipping document %s because no text was extracted", doc_id)
            continue

        metadata = _extract_metadata(record=record, metadata_fields=input_config.metadata_fields)
        yield DomainDocument(doc_id=doc_id, text=text, metadata=metadata)
