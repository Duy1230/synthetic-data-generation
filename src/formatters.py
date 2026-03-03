"""Output formatting, writing, and format conversion helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from src.config import OutputFileType
from src.schemas import GeneratedSample, OutputFormat, StringEnum, TaskType


class ResolvedOutputFileType(StringEnum):
    JSONL = "jsonl"
    JSON = "json"


def _resolve_output_file_type(
    path: Path,
    configured: OutputFileType | str,
) -> ResolvedOutputFileType:
    configured_value = (
        configured.value if isinstance(configured, OutputFileType) else str(configured)
    )
    if configured_value == OutputFileType.JSONL.value:
        return ResolvedOutputFileType.JSONL
    if configured_value == OutputFileType.JSON.value:
        return ResolvedOutputFileType.JSON
    if path.suffix.lower() == ".json":
        return ResolvedOutputFileType.JSON
    return ResolvedOutputFileType.JSONL


def _normalize_output_format(output_format: OutputFormat | str) -> str:
    value = output_format.value if isinstance(output_format, OutputFormat) else str(output_format)
    if value == OutputFormat.OPEN_CHAT.value:
        return OutputFormat.OPENAI_CHAT.value
    return value


def _source_payload(
    sample: GeneratedSample,
    *,
    include_context: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "doc_id": sample.source_doc_id,
        "chunk_id": sample.source_chunk_id,
    }
    source_start_char = sample.metadata.get("source_start_char")
    source_end_char = sample.metadata.get("source_end_char")
    if source_start_char is not None:
        payload["start_char"] = source_start_char
    if source_end_char is not None:
        payload["end_char"] = source_end_char
    if include_context:
        source_context = sample.metadata.get("source_context")
        if isinstance(source_context, str) and source_context.strip():
            payload["context"] = source_context
    return payload


def sample_to_record(
    sample: GeneratedSample,
    output_format: OutputFormat,
    *,
    include_source: bool = True,
    include_source_context: bool = True,
) -> dict[str, Any]:
    resolved_format = _normalize_output_format(output_format)
    source = _source_payload(sample, include_context=include_source_context)
    if resolved_format == OutputFormat.ALPACA.value:
        record: dict[str, Any] = {
            "instruction": sample.instruction,
            "input": sample.input,
            "output": sample.output,
            "metadata": sample.metadata,
        }
        if include_source:
            record["source"] = source
        return record

    if resolved_format == OutputFormat.SHAREGPT.value:
        user_text = sample.instruction.strip()
        if sample.input.strip():
            user_text = f"{user_text}\n\nContext:\n{sample.input.strip()}"
        record = {
            "conversations": [
                {"from": "human", "value": user_text},
                {"from": "gpt", "value": sample.output},
            ],
            "metadata": sample.metadata,
        }
        if include_source:
            record["source"] = source
        return record

    if resolved_format == OutputFormat.OPENAI_CHAT.value:
        user_text = sample.instruction.strip()
        if sample.input.strip():
            user_text = f"{user_text}\n\nContext:\n{sample.input.strip()}"
        record = {
            "messages": [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": sample.output},
            ],
            "metadata": sample.metadata,
        }
        if include_source:
            record["source"] = source
        return record

    raise ValueError(f"Unsupported output format: {resolved_format}")


class DatasetWriter:
    """Writer that serializes internal samples as JSONL or JSON array."""

    def __init__(
        self,
        *,
        output_path: Path,
        output_format: OutputFormat,
        append: bool,
        output_file_type: OutputFileType | str = OutputFileType.AUTO,
        include_source: bool = True,
        include_source_context: bool = True,
    ):
        self._output_path = output_path
        self._output_format = output_format
        self._output_file_type = _resolve_output_file_type(output_path, output_file_type)
        self._include_source = include_source
        self._include_source_context = include_source_context
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = None
        self._json_buffer: list[dict[str, Any]] = []

        if self._output_file_type == ResolvedOutputFileType.JSONL:
            mode = "a" if append else "w"
            self._handle = self._output_path.open(mode, encoding="utf-8")
            return

        # JSON array mode
        if append and self._output_path.exists():
            with self._output_path.open("r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if isinstance(existing, list):
                self._json_buffer = [item for item in existing if isinstance(item, dict)]
            else:
                self._json_buffer = []

    def write(self, sample: GeneratedSample) -> None:
        record = sample_to_record(
            sample,
            output_format=self._output_format,
            include_source=self._include_source,
            include_source_context=self._include_source_context,
        )
        if self._output_file_type == ResolvedOutputFileType.JSONL:
            assert self._handle is not None
            self._handle.write(json.dumps(record, ensure_ascii=False))
            self._handle.write("\n")
            return
        self._json_buffer.append(record)

    def close(self) -> None:
        if self._output_file_type == ResolvedOutputFileType.JSONL:
            assert self._handle is not None
            self._handle.flush()
            self._handle.close()
            return
        with self._output_path.open("w", encoding="utf-8") as handle:
            json.dump(self._json_buffer, handle, ensure_ascii=False, indent=2)


def _extract_from_sharegpt(record: dict[str, Any]) -> tuple[str, str]:
    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        return "", ""

    instruction = ""
    output = ""
    seen_user = False
    for item in conversations:
        if not isinstance(item, dict):
            continue
        role = str(item.get("from", "")).strip().lower()
        value = str(item.get("value", "")).strip()
        if not value:
            continue
        if role in {"human", "user"} and not instruction:
            instruction = value
            seen_user = True
            continue
        if role in {"gpt", "assistant"} and seen_user:
            output = value
            break
    return instruction, output


def _extract_from_openai_chat(record: dict[str, Any]) -> tuple[str, str]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return "", ""

    instruction = ""
    output = ""
    seen_user = False
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        value = str(item.get("content", "")).strip()
        if not value:
            continue
        if role == "user" and not instruction:
            instruction = value
            seen_user = True
            continue
        if role == "assistant" and seen_user:
            output = value
            break
    return instruction, output


def detect_record_format(record: dict[str, Any]) -> OutputFormat | None:
    if all(key in record for key in ("instruction", "input", "output")):
        return OutputFormat.ALPACA
    if "conversations" in record:
        return OutputFormat.SHAREGPT
    if "messages" in record:
        return OutputFormat.OPENAI_CHAT
    return None


def record_to_sample(
    record: dict[str, Any],
    *,
    index: int,
    input_format: OutputFormat | None = None,
) -> GeneratedSample | None:
    resolved_format = input_format or detect_record_format(record)
    if resolved_format is None:
        return None
    resolved_format_value = _normalize_output_format(resolved_format)

    instruction = ""
    input_text = ""
    output = ""
    metadata: dict[str, Any] = {}
    if isinstance(record.get("metadata"), dict):
        metadata = dict(record["metadata"])
    source_doc_id = str(metadata.get("source_doc_id", "converted"))
    source_chunk_id = str(metadata.get("source_chunk_id", "converted"))
    if isinstance(record.get("source"), dict):
        source_obj = record["source"]
        source_doc_id = str(source_obj.get("doc_id", source_doc_id))
        source_chunk_id = str(source_obj.get("chunk_id", source_chunk_id))
        if "context" in source_obj and isinstance(source_obj["context"], str):
            metadata["source_context"] = source_obj["context"]
        if "start_char" in source_obj:
            metadata["source_start_char"] = source_obj["start_char"]
        if "end_char" in source_obj:
            metadata["source_end_char"] = source_obj["end_char"]

    if resolved_format_value == OutputFormat.ALPACA.value:
        instruction = str(record.get("instruction", "")).strip()
        input_text = str(record.get("input", "")).strip()
        output = str(record.get("output", "")).strip()
    elif resolved_format_value == OutputFormat.SHAREGPT.value:
        instruction, output = _extract_from_sharegpt(record)
    else:
        instruction, output = _extract_from_openai_chat(record)

    if not instruction or not output:
        return None

    seed = f"{index}:{instruction}:{input_text}:{output}"
    sample_id = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:20]
    task_type_value = str(metadata.get("task_type", TaskType.INSTRUCT.value))
    try:
        task_type = TaskType(task_type_value)
    except ValueError:
        task_type = TaskType.INSTRUCT
    try:
        return GeneratedSample(
            sample_id=sample_id,
            task_type=task_type,
            instruction=instruction,
            input=input_text,
            output=output,
            source_doc_id=source_doc_id,
            source_chunk_id=source_chunk_id,
            metadata=metadata,
        )
    except ValidationError:
        return None


def _iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                yield payload


def _iter_json_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
        return

    if isinstance(payload, dict):
        for key in ("records", "data", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield item
                return
        yield payload
        return

    raise ValueError(f"Unsupported JSON payload type: {type(payload)!r}")


def iter_records(path: str | Path) -> Iterator[dict[str, Any]]:
    file_path = Path(path)
    if file_path.suffix.lower() == ".json":
        yield from _iter_json_records(file_path)
        return
    yield from _iter_jsonl_records(file_path)


def convert_dataset(
    *,
    input_path: str | Path,
    output_path: str | Path,
    output_format: OutputFormat,
    input_format: OutputFormat | None = None,
) -> tuple[int, int]:
    writer = DatasetWriter(
        output_path=Path(output_path),
        output_format=output_format,
        append=False,
        output_file_type=OutputFileType.AUTO,
        include_source=True,
        include_source_context=True,
    )
    converted = 0
    skipped = 0
    try:
        for index, record in enumerate(iter_records(input_path), start=1):
            sample = record_to_sample(record, index=index, input_format=input_format)
            if sample is None:
                skipped += 1
                continue
            writer.write(sample)
            converted += 1
    finally:
        writer.close()
    return converted, skipped


def dataset_stats(path: str | Path) -> dict[str, Any]:
    total = 0
    instruction_chars = 0
    output_chars = 0
    format_counts: dict[str, int] = {
        OutputFormat.ALPACA.value: 0,
        OutputFormat.SHAREGPT.value: 0,
        OutputFormat.OPENAI_CHAT.value: 0,
        "unknown": 0,
    }
    for index, record in enumerate(iter_records(path), start=1):
        total += 1
        fmt = detect_record_format(record)
        if fmt is None:
            format_counts["unknown"] += 1
            continue
        format_counts[_normalize_output_format(fmt)] += 1
        sample = record_to_sample(record, index=index, input_format=fmt)
        if sample is None:
            continue
        instruction_chars += len(sample.instruction)
        output_chars += len(sample.output)

    average_instruction_chars = instruction_chars / total if total else 0.0
    average_output_chars = output_chars / total if total else 0.0

    return {
        "total_records": total,
        "average_instruction_chars": round(average_instruction_chars, 2),
        "average_output_chars": round(average_output_chars, 2),
        "format_counts": format_counts,
    }
