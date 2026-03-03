"""Shared data schemas used across the generation pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

class StringEnum(str, Enum):
    """String-valued enum with value-style string rendering."""

    def __str__(self) -> str:
        return str(self.value)


class TaskType(StringEnum):
    QA = "qa"
    INSTRUCT = "instruct"
    SUMMARY = "summary"
    REASONING = "reasoning"
    CONVERSATION = "conversation"
    CREATIVE = "creative"


class Difficulty(StringEnum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    EXPERT = "expert"


class InputFormat(StringEnum):
    JSON = "json"
    JSONL = "jsonl"


class OutputFormat(StringEnum):
    """Supported output dataset formats.

    Note:
        `OPEN_CHAT` is kept for backward compatibility with older configs/CLIs.
    """

    ALPACA = "alpaca"
    SHAREGPT = "sharegpt"
    OPENAI_CHAT = "openai_chat"
    OPEN_CHAT = "open_chat"


class DomainDocument(BaseModel):
    """Normalized view of one source domain document."""

    doc_id: str
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextChunk(BaseModel):
    """Chunk extracted from a source document."""

    chunk_id: str
    doc_id: str
    index: int = Field(ge=0)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "TextChunk":
        if self.end_char < self.start_char:
            raise ValueError("end_char must be greater than or equal to start_char")
        return self


class GeneratedSample(BaseModel):
    """Normalized training sample before output-format conversion."""

    sample_id: str
    task_type: TaskType
    subtype: str = "general"
    difficulty: Difficulty = Difficulty.INTERMEDIATE
    instruction: str = Field(min_length=1)
    input: str = ""
    output: str = Field(min_length=1)
    quality_score: float | None = None
    source_doc_id: str
    source_chunk_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    def canonical_text(self) -> str:
        """Returns a normalized text form used by deduplication."""
        return "\n".join(
            [
                self.instruction.strip(),
                self.input.strip(),
                self.output.strip(),
            ]
        ).strip()


class CheckpointState(BaseModel):
    """Serializable checkpoint state for resumable runs."""

    processed_chunk_ids: list[str] = Field(default_factory=list)
    failed_chunk_ids: list[str] = Field(default_factory=list)
    generated_samples: int = 0
    accepted_samples: int = 0
    filtered_samples: int = 0
    failed_chunks: int = 0
