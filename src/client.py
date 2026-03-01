"""Async OpenAI-compatible client wrapper with retries and concurrency limits."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from src.config import LLMConfig

LOGGER = logging.getLogger(__name__)


class LLMClient:
    """Thin async client to interact with OpenAI-compatible chat endpoints."""

    def __init__(self, config: LLMConfig):
        self._config = config
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=float(config.timeout_seconds),
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = [
            {"role": "system", "content": system_prompt or self._config.system_prompt},
            {"role": "user", "content": prompt},
        ]

        async with self._semaphore:
            return await self._generate_with_retries(messages=messages)

    async def _generate_with_retries(self, messages: list[dict[str, str]]) -> str:
        use_json_mode = self._config.json_mode
        for attempt in range(self._config.retries + 1):
            try:
                return await self._chat_completion(
                    messages=messages,
                    use_json_mode=use_json_mode,
                )
            except Exception as exc:  # noqa: BLE001
                if use_json_mode and self._looks_like_json_mode_error(exc):
                    LOGGER.warning(
                        "JSON mode unsupported by backend; retrying without response_format"
                    )
                    use_json_mode = False
                    continue

                if attempt >= self._config.retries or not self._is_retryable(exc):
                    raise

                sleep_for = min(2**attempt, 30) + random.uniform(0.0, 0.25)
                LOGGER.warning(
                    "LLM request failed (%s/%s): %s. Retrying in %.2fs.",
                    attempt + 1,
                    self._config.retries + 1,
                    type(exc).__name__,
                    sleep_for,
                )
                await asyncio.sleep(sleep_for)

        raise RuntimeError("LLM request failed after retries")

    async def _chat_completion(
        self,
        messages: list[dict[str, str]],
        use_json_mode: bool,
    ) -> str:
        params: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
        }
        if use_json_mode:
            params["response_format"] = {"type": "json_object"}

        response = await self._client.chat.completions.create(**params)
        if not response.choices:
            return ""

        message = response.choices[0].message
        content = message.content or ""
        if isinstance(content, str):
            return content.strip()

        # Some backends may return structured content chunks.
        if isinstance(content, list):
            values: list[str] = []
            for item in content:
                if isinstance(item, str):
                    values.append(item)
                    continue
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    values.append(item["text"])
            return "\n".join(values).strip()

        return str(content).strip()

    @staticmethod
    def _looks_like_json_mode_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return (
            "response_format" in message
            or "json mode" in message
            or "json_object" in message
            or "not supported" in message
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        retryable_types = (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            InternalServerError,
            TimeoutError,
            ConnectionError,
        )
        return isinstance(exc, retryable_types)
