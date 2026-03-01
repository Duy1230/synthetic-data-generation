"""Output formatting, writing, and format conversion helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from src.schemas import GeneratedSample, OutputFormat


def sample_to_record(sample: GeneratedSample, output_format: OutputFormat) -> dict[str, Any]:
    if output_format == "alpaca":
        return {
            "instruction": sample.instruction,
            "input": sample.input,
            "output": sample.output,
            "metadata": sample.metadata,
        }

    if output_format == "sharegpt":
        user_text = sample.instruction.strip()
        if sample.input.strip():
            user_text = f"{user_text}\n\nContext:\n{sample.input.strip()}"
        return {
            "conversations": [
                {"from": "human", "value": user_text},
                {"from": "gpt", "value": sample.output},
            ],
            "metadata": sample.metadata,
        }

    if output_format == "openai_chat":
        user_text = sample.instruction.strip()
        if sample.input.strip():
            user_text = f"{user_text}\n\nContext:\n{sample.input.strip()}"
        return {
            "messages": [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": sample.output},
            ],
            "metadata": sample.metadata,
        }

    raise ValueError(f"Unsupported output format: {output_format}")


class DatasetWriter:
    """JSONL writer that serializes internal samples in a target format."""

    def __init__(self, *, output_path: Path, output_format: OutputFormat, append: bool):
        self._output_path = output_path
        self._output_format = output_format
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        self._handle = self._output_path.open(mode, encoding="utf-8")

    def write(self, sample: GeneratedSample) -> None:
        record = sample_to_record(sample, output_format=self._output_format)
        self._handle.write(json.dumps(record, ensure_ascii=False))
        self._handle.write("\n")

    def close(self) -> None:
        self._handle.flush()
        self._handle.close()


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
        return "alpaca"
    if "conversations" in record:
        return "sharegpt"
    if "messages" in record:
        return "openai_chat"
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

    instruction = ""
    input_text = ""
    output = ""
    metadata: dict[str, Any] = {}
    if isinstance(record.get("metadata"), dict):
        metadata = dict(record["metadata"])

    if resolved_format == "alpaca":
        instruction = str(record.get("instruction", "")).strip()
        input_text = str(record.get("input", "")).strip()
        output = str(record.get("output", "")).strip()
    elif resolved_format == "sharegpt":
        instruction, output = _extract_from_sharegpt(record)
    else:
        instruction, output = _extract_from_openai_chat(record)

    if not instruction or not output:
        return None

    seed = f"{index}:{instruction}:{input_text}:{output}"
    sample_id = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:20]
    task_type = str(metadata.get("task_type", "instruct"))
    if task_type not in {
        "qa",
        "instruct",
        "summary",
        "reasoning",
        "conversation",
        "creative",
    }:
        task_type = "instruct"
    try:
        return GeneratedSample(
            sample_id=sample_id,
            task_type=task_type,
            instruction=instruction,
            input=input_text,
            output=output,
            source_doc_id=str(metadata.get("source_doc_id", "converted")),
            source_chunk_id=str(metadata.get("source_chunk_id", "converted")),
            metadata=metadata,
        )
    except ValidationError:
        return None


def iter_jsonl_records(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                yield payload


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
    )
    converted = 0
    skipped = 0
    try:
        for index, record in enumerate(iter_jsonl_records(input_path), start=1):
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
        "alpaca": 0,
        "sharegpt": 0,
        "openai_chat": 0,
        "unknown": 0,
    }
    for index, record in enumerate(iter_jsonl_records(path), start=1):
        total += 1
        fmt = detect_record_format(record)
        if fmt is None:
            format_counts["unknown"] += 1
            continue
        format_counts[fmt] += 1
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
