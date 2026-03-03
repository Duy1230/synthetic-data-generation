"""Response parsing utilities for model outputs."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from src.schemas import Difficulty, GeneratedSample, TaskType, TextChunk

LOGGER = logging.getLogger(__name__)

_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _extract_balanced_json(text: str) -> str | None:
    for start_idx, char in enumerate(text):
        if char not in "{[":
            continue

        opening = char
        closing = "}" if opening == "{" else "]"
        depth = 0
        in_string = False
        escaped = False

        for index in range(start_idx, len(text)):
            token = text[index]
            if escaped:
                escaped = False
                continue
            if token == "\\":
                escaped = True
                continue
            if token == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if token == opening:
                depth += 1
            elif token == closing:
                depth -= 1
                if depth == 0:
                    return text[start_idx : index + 1]
    return None


def _decode_json(response_text: str) -> Any:
    stripped = response_text.strip()
    if not stripped:
        return []

    candidates = [stripped]
    candidates.extend(match.group(1).strip() for match in _FENCE_PATTERN.finditer(stripped))
    balanced = _extract_balanced_json(stripped)
    if balanced:
        candidates.append(balanced)

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not decode valid JSON from model response")


def _coerce_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if isinstance(payload, dict):
        for key in ("samples", "items", "data", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]

    return []


def _format_reasoning_output(item: dict[str, Any]) -> str:
    reasoning = _to_text(item.get("reasoning") or item.get("analysis"))
    answer = _to_text(item.get("answer") or item.get("output"))
    if reasoning and answer:
        return f"{reasoning}\n\nFinal answer: {answer}"
    return reasoning or answer


def _extract_conversation(item: dict[str, Any]) -> list[dict[str, str]]:
    candidates = item.get("messages")
    if not isinstance(candidates, list):
        candidates = item.get("conversations")
    if not isinstance(candidates, list):
        return []

    normalized: list[dict[str, str]] = []
    for message in candidates:
        if not isinstance(message, dict):
            continue
        role = _to_text(message.get("role") or message.get("from")).lower()
        content = _to_text(message.get("content") or message.get("value"))
        if not role or not content:
            continue
        if role in {"human", "user"}:
            role = "user"
        elif role in {"assistant", "gpt"}:
            role = "assistant"
        normalized.append({"role": role, "content": content})
    return normalized


def _map_item_to_fields(task_type: TaskType, item: dict[str, Any]) -> tuple[str, str, str]:
    if task_type == "qa":
        instruction = _to_text(item.get("question") or item.get("instruction"))
        input_text = _to_text(item.get("input") or item.get("context"))
        output = _to_text(item.get("answer") or item.get("output"))
        return instruction, input_text, output

    if task_type == "instruct":
        instruction = _to_text(
            item.get("instruction") or item.get("prompt") or item.get("question")
        )
        input_text = _to_text(item.get("input") or item.get("context"))
        output = _to_text(item.get("output") or item.get("answer") or item.get("response"))
        return instruction, input_text, output

    if task_type == "summary":
        instruction = _to_text(item.get("instruction"))
        if not instruction:
            instruction = "Summarize the following domain content."
        input_text = _to_text(item.get("input"))
        output = _to_text(item.get("summary") or item.get("output") or item.get("answer"))
        return instruction, input_text, output

    if task_type == "reasoning":
        instruction = _to_text(item.get("question") or item.get("instruction"))
        input_text = _to_text(item.get("input") or item.get("context"))
        output = _format_reasoning_output(item)
        return instruction, input_text, output

    if task_type == "conversation":
        messages = _extract_conversation(item)
        if not messages:
            instruction = _to_text(item.get("instruction") or item.get("question"))
            input_text = _to_text(item.get("input") or item.get("context"))
            output = _to_text(item.get("output") or item.get("answer"))
            return instruction, input_text, output

        user_turns = [m for m in messages if m["role"] == "user"]
        assistant_turns = [m for m in messages if m["role"] == "assistant"]
        instruction = user_turns[0]["content"] if user_turns else ""
        output = assistant_turns[-1]["content"] if assistant_turns else ""
        if len(messages) > 2:
            middle = messages[1:-1]
            input_text = "\n".join(
                f"{message['role']}: {message['content']}" for message in middle
            )
        else:
            input_text = ""
        return instruction, input_text, output

    # creative
    instruction = _to_text(
        item.get("instruction") or item.get("prompt") or item.get("question")
    )
    input_text = _to_text(item.get("input") or item.get("context") or item.get("scenario"))
    output = _to_text(item.get("output") or item.get("answer") or item.get("response"))
    return instruction, input_text, output


class ResponseParser:
    """Parses model output into normalized, validated samples."""

    def parse(
        self,
        *,
        task_type: TaskType,
        response_text: str,
        chunk: TextChunk,
        subtype: str = "general",
        difficulty: Difficulty = Difficulty.INTERMEDIATE,
        expected_count: int | None = None,
    ) -> list[GeneratedSample]:
        try:
            payload = _decode_json(response_text)
        except ValueError as exc:
            LOGGER.warning(
                "Could not parse JSON for chunk %s task %s: %s",
                chunk.chunk_id,
                task_type,
                exc,
            )
            return []

        items = _coerce_items(payload)
        if expected_count is not None and expected_count > 0:
            items = items[:expected_count]

        samples: list[GeneratedSample] = []
        for item_index, item in enumerate(items):
            instruction, input_text, output = _map_item_to_fields(task_type, item)
            if not instruction or not output:
                continue

            seed = (
                f"{chunk.chunk_id}:{task_type}:{item_index}:"
                f"{instruction}:{input_text}:{output}"
            )
            sample_id = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:20]
            metadata = dict(chunk.metadata)
            metadata["task_type"] = task_type.value
            metadata["subtype"] = subtype
            metadata["difficulty"] = difficulty.value
            metadata["source_doc_id"] = chunk.doc_id
            metadata["source_chunk_id"] = chunk.chunk_id
            metadata["source_context"] = chunk.text
            metadata["source_start_char"] = chunk.start_char
            metadata["source_end_char"] = chunk.end_char

            try:
                sample = GeneratedSample(
                    sample_id=sample_id,
                    task_type=task_type,
                    subtype=subtype,
                    difficulty=difficulty,
                    instruction=instruction,
                    input=input_text,
                    output=output,
                    source_doc_id=chunk.doc_id,
                    source_chunk_id=chunk.chunk_id,
                    metadata=metadata,
                )
            except ValidationError:
                continue

            samples.append(sample)

        return samples
