"""Advanced quality pipeline stages for generated samples."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from src.client import LLMClient
from src.config import QualityPipelineConfig
from src.prompt_manager import PromptManager
from src.schemas import GeneratedSample, TextChunk

LOGGER = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _safe_json_loads(response_text: str) -> Any:
    stripped = response_text.strip()
    if not stripped:
        return {}

    candidates = [stripped]
    candidates.extend(match.group(1).strip() for match in _FENCE_RE.finditer(stripped))
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return {}


def _jaccard_similarity(left: str, right: str) -> float:
    left_tokens = set(_WORD_RE.findall(left.lower()))
    right_tokens = set(_WORD_RE.findall(right.lower()))
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / union if union else 0.0


class QualityPipeline:
    """Composable async quality pipeline stages."""

    def __init__(
        self,
        *,
        config: QualityPipelineConfig,
        client: LLMClient,
        prompt_manager: PromptManager,
    ):
        self._config = config
        self._client = client
        self._prompt_manager = prompt_manager

    async def apply(
        self,
        *,
        sample: GeneratedSample,
        chunk: TextChunk,
    ) -> GeneratedSample | None:
        current = sample

        if (
            self._config.self_verification.enabled
            and current.task_type in self._config.self_verification.apply_task_types
        ):
            if not await self._self_verify(sample=current, chunk=chunk):
                return None

        if self._config.self_refinement.enabled:
            current = await self._self_refine(sample=current, chunk=chunk)

        if self._config.llm_judge.enabled:
            score = await self._judge(sample=current, chunk=chunk)
            if score is None:
                return None
            current = current.model_copy(update={"quality_score": score})
            if score < self._config.llm_judge.min_score:
                return None

        return current

    async def apply_batch(
        self,
        *,
        samples: list[GeneratedSample],
        chunk: TextChunk,
    ) -> list[GeneratedSample]:
        if not samples:
            return []
        tasks = [self.apply(sample=sample, chunk=chunk) for sample in samples]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        accepted: list[GeneratedSample] = []
        for result in results:
            if isinstance(result, Exception):
                LOGGER.warning("Quality pipeline stage failed: %s", result)
                continue
            if result is not None:
                accepted.append(result)
        return accepted

    async def _self_verify(self, *, sample: GeneratedSample, chunk: TextChunk) -> bool:
        prompt = self._prompt_manager.render_quality(
            "verify",
            question=sample.instruction,
            candidate_answer=sample.output,
            chunk_text=chunk.text,
        )
        response = await self._client.generate(prompt=prompt)
        payload = _safe_json_loads(response)
        if not isinstance(payload, dict):
            return False

        independent_answer = str(payload.get("independent_answer", "")).strip()
        if not independent_answer:
            return False

        supported = payload.get("supported", True)
        if isinstance(supported, str):
            supported = supported.strip().lower() in {"true", "yes", "1"}
        similarity = _jaccard_similarity(sample.output, independent_answer)
        return bool(supported) and (
            similarity >= self._config.self_verification.similarity_threshold
        )

    async def _self_refine(
        self,
        *,
        sample: GeneratedSample,
        chunk: TextChunk,
    ) -> GeneratedSample:
        refined = sample
        for _ in range(self._config.self_refinement.max_iterations):
            critique_prompt = self._prompt_manager.render_quality(
                "critique",
                sample=refined.model_dump(),
                chunk_text=chunk.text,
            )
            critique_response = await self._client.generate(prompt=critique_prompt)
            critique_payload = _safe_json_loads(critique_response)
            if not isinstance(critique_payload, dict):
                break

            refine_prompt = self._prompt_manager.render_quality(
                "refine",
                sample=refined.model_dump(),
                critique=critique_payload,
                chunk_text=chunk.text,
            )
            refined_response = await self._client.generate(prompt=refine_prompt)
            refined_payload = _safe_json_loads(refined_response)
            if not isinstance(refined_payload, dict):
                break

            instruction = str(
                refined_payload.get("instruction", refined.instruction)
            ).strip()
            input_text = str(refined_payload.get("input", refined.input)).strip()
            output = str(refined_payload.get("output", refined.output)).strip()
            if not instruction or not output:
                break

            refined = refined.model_copy(
                update={
                    "instruction": instruction,
                    "input": input_text,
                    "output": output,
                }
            )

        return refined

    async def _judge(self, *, sample: GeneratedSample, chunk: TextChunk) -> float | None:
        prompt = self._prompt_manager.render_quality(
            "judge",
            sample=sample.model_dump(),
            chunk_text=chunk.text,
        )
        response = await self._client.generate(prompt=prompt)
        payload = _safe_json_loads(response)
        if not isinstance(payload, dict):
            return None

        keys = ("relevance", "accuracy", "helpfulness", "complexity")
        values: list[float] = []
        for key in keys:
            score = _as_float(payload.get(key))
            if score is None:
                continue
            values.append(max(0.0, min(5.0, score)))
        if not values:
            return None
        return sum(values) / len(values)
