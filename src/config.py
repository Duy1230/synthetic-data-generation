"""Configuration models and loading helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from src.schemas import Difficulty, InputFormat, OutputFormat, StringEnum, TaskType


class SubtypeSelection(StringEnum):
    RANDOM = "random"
    ROUND_ROBIN = "round_robin"
    ALL = "all"


class EvolutionStrategy(StringEnum):
    DEEPEN = "deepen"
    CONSTRAIN = "constrain"
    CONCRETIZE = "concretize"
    WIDEN = "widen"


class OutputFileType(StringEnum):
    AUTO = "auto"
    JSONL = "jsonl"
    JSON = "json"


class LLMProvider(StringEnum):
    AUTO = "auto"
    OPENAI_COMPATIBLE = "openai_compatible"
    HF_TRANSFORMERS = "hf_transformers"


class LLMAutoPreference(StringEnum):
    OPENAI_COMPATIBLE = "openai_compatible"
    HF_TRANSFORMERS = "hf_transformers"


class HFTorchDType(StringEnum):
    AUTO = "auto"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"


class InputConfig(BaseModel):
    path: str
    format: InputFormat = InputFormat.JSONL
    text_fields: list[str] = Field(default_factory=lambda: ["text"])
    id_field: str | None = None
    metadata_fields: list[str] = Field(default_factory=list)
    encoding: str = "utf-8"

    @field_validator("text_fields")
    @classmethod
    def _validate_text_fields(cls, value: list[str]) -> list[str]:
        cleaned = [field.strip() for field in value if field.strip()]
        if not cleaned:
            raise ValueError(
                "input.text_fields must include at least one field")
        return cleaned


class ChunkingConfig(BaseModel):
    enabled: bool = True
    max_chunk_size: int = Field(default=2000, gt=0)
    overlap: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def _validate_overlap(self) -> "ChunkingConfig":
        if self.enabled and self.overlap >= self.max_chunk_size:
            raise ValueError(
                "chunking.overlap must be smaller than max_chunk_size")
        return self


class LLMConfig(BaseModel):
    provider: LLMProvider = LLMProvider.AUTO
    auto_preference: LLMAutoPreference = LLMAutoPreference.OPENAI_COMPATIBLE
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "not-needed"
    model: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
    max_tokens: int = Field(default=2048, gt=0)
    concurrency: int = Field(default=16, ge=1)
    timeout_seconds: int = Field(default=120, gt=0)
    retries: int = Field(default=3, ge=0)
    json_mode: bool = True
    hf_device_map: str = "auto"
    hf_torch_dtype: HFTorchDType = HFTorchDType.AUTO
    hf_trust_remote_code: bool = True
    hf_cache_dir: str | None = None
    hf_enable_thinking: bool | None = None
    preflight_check: bool = True
    preflight_timeout_seconds: float = Field(default=2.0, gt=0.0)
    system_prompt: str = (
        "You are an expert data generator. Return only valid JSON matching the "
        "requested schema."
    )

    @model_validator(mode="after")
    def _validate_provider_fields(self) -> "LLMConfig":
        if not self.model.strip():
            raise ValueError("llm.model must not be empty")
        requires_base_url = self.provider in {
            LLMProvider.OPENAI_COMPATIBLE,
            LLMProvider.AUTO,
        }
        if requires_base_url and not self.base_url.strip():
            raise ValueError(
                "llm.base_url must not be empty for openai_compatible/auto"
            )
        return self


class GenerationConfig(BaseModel):
    task_types: list[TaskType] = Field(
        default_factory=lambda: [
            TaskType.QA,
            TaskType.INSTRUCT,
            TaskType.SUMMARY,
            TaskType.REASONING,
            TaskType.CONVERSATION,
            TaskType.CREATIVE,
        ]
    )
    samples_per_chunk: int = Field(default=3, ge=1)
    prompt_dir: str = "prompts"
    difficulty_levels: list[Difficulty] = Field(
        default_factory=lambda: [
            Difficulty.BEGINNER,
            Difficulty.INTERMEDIATE,
            Difficulty.EXPERT,
        ]
    )
    subtype_selection: SubtypeSelection = SubtypeSelection.RANDOM
    subtypes_per_chunk: int = Field(default=2, ge=1)
    subtype_overrides: dict[TaskType, list[str]] = Field(default_factory=dict)

    @field_validator("task_types")
    @classmethod
    def _validate_task_types(cls, value: list[TaskType]) -> list[TaskType]:
        deduped: list[TaskType] = []
        for item in value:
            if item not in deduped:
                deduped.append(item)
        if not deduped:
            raise ValueError(
                "generation.task_types must include at least one task type")
        return deduped

    @field_validator("difficulty_levels")
    @classmethod
    def _validate_difficulty_levels(cls, value: list[Difficulty]) -> list[Difficulty]:
        deduped: list[Difficulty] = []
        for item in value:
            if item not in deduped:
                deduped.append(item)
        if not deduped:
            raise ValueError(
                "generation.difficulty_levels must include at least one value")
        return deduped

    @field_validator("subtype_overrides")
    @classmethod
    def _validate_subtype_overrides(
        cls,
        value: dict[TaskType, list[str]],
    ) -> dict[TaskType, list[str]]:
        normalized: dict[TaskType, list[str]] = {}
        for task_type, subtypes in value.items():
            cleaned = [item.strip() for item in subtypes if item.strip()]
            if not cleaned:
                continue
            deduped: list[str] = []
            for subtype in cleaned:
                if subtype not in deduped:
                    deduped.append(subtype)
            normalized[task_type] = deduped
        return normalized


class OutputConfig(BaseModel):
    format: OutputFormat = OutputFormat.ALPACA
    path: str = "output/sft_dataset.jsonl"
    overwrite: bool = False
    file_type: OutputFileType = OutputFileType.AUTO
    include_source: bool = True
    include_source_context: bool = True


class QualityConfig(BaseModel):
    min_instruction_length: int = Field(default=10, ge=0)
    min_response_length: int = Field(default=50, ge=0)
    max_response_length: int = Field(default=4096, gt=0)
    dedup: bool = True
    dedup_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    min_quality_score: float | None = Field(default=None, ge=0.0, le=5.0)

    @model_validator(mode="after")
    def _validate_lengths(self) -> "QualityConfig":
        if self.max_response_length < self.min_response_length:
            raise ValueError(
                "quality.max_response_length must be greater than or equal to "
                "quality.min_response_length"
            )
        return self


class CheckpointConfig(BaseModel):
    enabled: bool = True
    dir: str = ".checkpoints"
    save_every: int = Field(default=100, ge=1)


class SelfVerificationConfig(BaseModel):
    enabled: bool = True
    similarity_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    apply_task_types: list[TaskType] = Field(
        default_factory=lambda: [
            TaskType.QA,
            TaskType.REASONING,
            TaskType.CONVERSATION,
        ]
    )


class SelfRefinementConfig(BaseModel):
    enabled: bool = False
    max_iterations: int = Field(default=1, ge=1, le=3)


class LLMJudgeConfig(BaseModel):
    enabled: bool = True
    min_score: float = Field(default=3.0, ge=0.0, le=5.0)


class EvolInstructConfig(BaseModel):
    enabled: bool = False
    strategies: list[EvolutionStrategy] = Field(
        default_factory=lambda: [
            EvolutionStrategy.DEEPEN,
            EvolutionStrategy.CONSTRAIN,
            EvolutionStrategy.CONCRETIZE,
            EvolutionStrategy.WIDEN,
        ]
    )
    apply_task_types: list[TaskType] = Field(
        default_factory=lambda: [
            TaskType.INSTRUCT,
            TaskType.REASONING,
            TaskType.CREATIVE,
        ]
    )

    @field_validator("strategies")
    @classmethod
    def _validate_strategies(
        cls,
        value: list[EvolutionStrategy],
    ) -> list[EvolutionStrategy]:
        deduped: list[EvolutionStrategy] = []
        for strategy in value:
            if strategy not in deduped:
                deduped.append(strategy)
        if not deduped:
            raise ValueError(
                "quality_pipeline.evol_instruct.strategies cannot be empty")
        return deduped


class QualityPipelineConfig(BaseModel):
    self_verification: SelfVerificationConfig = Field(
        default_factory=SelfVerificationConfig
    )
    self_refinement: SelfRefinementConfig = Field(
        default_factory=SelfRefinementConfig)
    llm_judge: LLMJudgeConfig = Field(default_factory=LLMJudgeConfig)
    evol_instruct: EvolInstructConfig = Field(
        default_factory=EvolInstructConfig)


class AppConfig(BaseModel):
    input: InputConfig
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    quality_pipeline: QualityPipelineConfig = Field(
        default_factory=QualityPipelineConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)

    def run_hash(self) -> str:
        payload = self.model_dump_json(exclude_none=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    def resolve_path(self, path_value: str, config_path: Path) -> Path:
        candidate = Path(path_value)
        if candidate.is_absolute():
            return candidate
        return (config_path.parent / candidate).resolve()


def load_config(config_path: str | Path) -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    return AppConfig.model_validate(raw)
