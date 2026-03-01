"""Instruction complexity evolution for synthetic samples."""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from src.client import LLMClient
from src.config import EvolInstructConfig
from src.prompt_manager import PromptManager
from src.schemas import GeneratedSample, TextChunk

LOGGER = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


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


class EvolInstructEngine:
    """Applies EvolInstruct-style complexity evolution on generated samples."""

    def __init__(
        self,
        *,
        config: EvolInstructConfig,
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
    ) -> GeneratedSample:
        if not self._config.enabled:
            return sample
        if sample.task_type not in self._config.apply_task_types:
            return sample

        strategy = random.choice(self._config.strategies)
        evolved_instruction = await self._evolve_instruction(
            instruction=sample.instruction,
            strategy=strategy,
            chunk=chunk,
        )
        if not evolved_instruction:
            return sample

        evolved_output = await self._answer_instruction(
            instruction=evolved_instruction,
            chunk=chunk,
        )
        if not evolved_output:
            return sample

        metadata = dict(sample.metadata)
        metadata["evolution_strategy"] = strategy
        return sample.model_copy(
            update={
                "instruction": evolved_instruction,
                "output": evolved_output,
                "metadata": metadata,
            }
        )

    async def apply_batch(
        self,
        *,
        samples: list[GeneratedSample],
        chunk: TextChunk,
    ) -> list[GeneratedSample]:
        if not samples:
            return []
        evolved: list[GeneratedSample] = []
        for sample in samples:
            try:
                evolved.append(await self.apply(sample=sample, chunk=chunk))
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("EvolInstruct failed for sample %s: %s", sample.sample_id, exc)
                evolved.append(sample)
        return evolved

    async def _evolve_instruction(
        self,
        *,
        instruction: str,
        strategy: str,
        chunk: TextChunk,
    ) -> str:
        prompt = self._prompt_manager.render_quality(
            "evolve",
            instruction=instruction,
            strategy=strategy,
            chunk_text=chunk.text,
        )
        response = await self._client.generate(prompt=prompt)
        payload = _safe_json_loads(response)
        if isinstance(payload, dict):
            candidate = str(payload.get("evolved_instruction", "")).strip()
            if candidate:
                return candidate
        return ""

    async def _answer_instruction(self, *, instruction: str, chunk: TextChunk) -> str:
        prompt = (
            "Answer the following instruction using only the context. "
            "Return JSON only with shape {\"output\": \"...\"}.\n\n"
            f"Instruction:\n{instruction}\n\n"
            f"Context metadata:\n{json.dumps(chunk.metadata, ensure_ascii=False)}\n\n"
            f"Context text:\n{chunk.text}"
        )
        response = await self._client.generate(prompt=prompt)
        payload = _safe_json_loads(response)
        if isinstance(payload, dict):
            output = str(payload.get("output", "")).strip()
            if output:
                return output
        return ""
